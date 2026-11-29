//! Notification coalescing around eventfd reaping and foreign-wake draining.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    task::{Wake, Waker},
    time::Duration,
};

use super::{new_sleep_notifier, SleepNotifier};

#[derive(Default)]
struct Count(AtomicUsize);

impl Wake for Count {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn notification_count(notifier: &SleepNotifier) -> u64 {
    let fd = notifier.eventfd_fd();
    let mut readiness = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    if unsafe { libc::poll(&mut readiness, 1, 0) } == 0 {
        return 0;
    }
    let mut value = 0u64;
    assert_eq!(
        unsafe { libc::read(fd, (&mut value as *mut u64).cast(), 8) },
        8
    );
    value
}

#[test]
fn forced_wakes_of_an_awake_owner_coalesce_into_one_preemption_flag() {
    let notifier = new_sleep_notifier().unwrap();
    let count = Arc::new(Count::default());
    let waker = Waker::from(count.clone());
    for _ in 0..32 {
        notifier.queue_waker(waker.clone(), true);
    }
    assert!(notifier.forced_wake_pending());
    assert_eq!(notification_count(&notifier), 0);
    assert_eq!(notifier.process_foreign_wakes(), 32);
    assert_eq!(count.0.load(Ordering::Relaxed), 32);
    assert!(!notifier.forced_wake_pending());
    assert_eq!(notifier.process_foreign_wakes(), 0);
    // A later forced wake must preempt again.
    notifier.queue_waker(waker, true);
    assert!(notifier.forced_wake_pending());
    assert_eq!(notifier.process_foreign_wakes(), 1);
}

#[test]
fn forced_wake_after_an_ordinary_wake_requests_preemption() {
    let notifier = new_sleep_notifier().unwrap();
    let waker = Waker::from(Arc::new(Count::default()));
    notifier.queue_waker(waker.clone(), false);
    assert!(!notifier.forced_wake_pending());
    notifier.queue_waker(waker, true);
    assert!(notifier.forced_wake_pending());
    assert_eq!(notification_count(&notifier), 0);
    assert_eq!(notifier.process_foreign_wakes(), 2);
}

#[test]
fn forced_wake_of_a_sleeping_owner_writes_the_eventfd() {
    let notifier = new_sleep_notifier().unwrap();
    let waker = Waker::from(Arc::new(Count::default()));
    notifier.prepare_to_sleep();
    notifier.queue_waker(waker.clone(), true);
    notifier.queue_waker(waker, true);
    assert_eq!(notification_count(&notifier), 1);
    assert_eq!(notifier.process_foreign_wakes(), 2);
    notifier.wake_up();
}

#[test]
fn an_aborted_park_without_wake_up_causes_a_spurious_eventfd_write() {
    // Models the pre-fix bug directly: prepare_to_sleep without a matching
    // wake_up (an aborted park that skipped it) leaves should_notify set, so
    // an unrelated, non-forced notify that arrives afterwards -- while the
    // owner is simply running, not asleep -- still writes the eventfd.
    let notifier = new_sleep_notifier().unwrap();
    let waker = Waker::from(Arc::new(Count::default()));
    notifier.prepare_to_sleep();
    // (an aborted park: no wake_up() here, which is exactly the bug)
    notifier.queue_waker(waker, false);
    assert_eq!(notification_count(&notifier), 1, "spurious eventfd write");
}

#[test]
fn wake_up_after_an_aborted_park_prevents_the_spurious_write() {
    let notifier = new_sleep_notifier().unwrap();
    let waker = Waker::from(Arc::new(Count::default()));
    notifier.prepare_to_sleep();
    notifier.wake_up(); // the fix: always called once the park is settled
    notifier.queue_waker(waker, false);
    assert_eq!(notification_count(&notifier), 0, "no eventfd write expected");
}

#[test]
fn sleeping_owner_is_notified_for_a_non_forced_batch() {
    let notifier = new_sleep_notifier().unwrap();
    let count = Arc::new(Count::default());
    let waker = Waker::from(count.clone());
    notifier.prepare_to_sleep();
    for _ in 0..32 {
        notifier.queue_waker(waker.clone(), false);
    }
    assert_eq!(notification_count(&notifier), 1);
    assert_eq!(notifier.process_foreign_wakes(), 32);
    assert_eq!(count.0.load(Ordering::Relaxed), 32);
    notifier.wake_up();
}

#[test]
fn accepted_wake_is_visible_before_the_submitter_returns() {
    let notifier = new_sleep_notifier().unwrap();
    let count = Arc::new(Count::default());
    let (queued_tx, queued_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let remote = notifier.clone();
    let remote_count = count.clone();
    let worker = std::thread::spawn(move || {
        super::test_support::pause_next_foreign_wake(queued_tx, resume_rx);
        remote.queue_waker(Waker::from(remote_count), true);
    });
    queued_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let drained = notifier.process_foreign_wakes();
    resume_tx.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(drained, 1);
    assert_eq!(count.0.load(Ordering::Relaxed), 1);
}
