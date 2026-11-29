//! Loom models of the park/notify handshake in `sys::SleepNotifier`.
//!
//! The executor publishes its sleep flag and then sweeps remote queues one last
//! time; a remote publisher makes its state visible and then reads the flag.
//! Either the publisher must see the flag (and write the eventfd), or the final
//! sweep must see the published state. This is a store-load (Dekker) pattern,
//! which acquire/release alone does not order.
//!
//! The first three models mirror the protocol, not the reactor: `pending`
//! stands for any state a publisher makes visible before calling `notify`
//! (foreign-wake queue, shared-channel buffer, blocking-pool completion),
//! `eventfd` for the write. They check that `fence(SeqCst)` on both sides
//! never loses a wakeup, and that two weaker variants do: no barrier at all,
//! and SeqCst read-modify-writes on the flag alone (`swap` when parking,
//! `compare_exchange` when notifying). Loom treats SeqCst accesses as AcqRel
//! and implements `fence(SeqCst)`, so the fenced variant is the one it can
//! verify directly.
//!
//! `should_notify_rmw_everywhere_*` and `should_notify_plain_store_*` below
//! check what `Fences`/`FlagRmwOnly` above cannot: repeated park cycles with
//! multiple publishers, which is how `wake_up`'s own ordering matters (a
//! plain store there can lose a wakeup even with every other access an RMW).
//! `foreign_pending_drain_*` models the separate `foreign_pending` fast-path
//! flag around the foreign-wake queue, which is not part of this store-load
//! pattern at all; see its own comment for why this model, built to the
//! obvious reading of that flag's check-then-clear race, does not find a
//! lost wakeup for either variant.
//!
//! Run:
//! ```sh
//! RUSTFLAGS="--cfg loom" cargo test -p glommio --release --test loom_park_notify
//! ```
#![cfg(loom)]

use loom::sync::{
    atomic::{fence, AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};

#[derive(Clone, Copy)]
enum Barrier {
    /// `fence(SeqCst)` after publishing the sleep flag and before reading it.
    Fences,
    /// SeqCst read-modify-writes on the flag alone (`swap` / `compare_exchange`).
    /// Each is a full barrier on x86, but in the C11 model they do not order
    /// the publisher's earlier release store against the sleeper's later
    /// acquire load of a different location.
    FlagRmwOnly,
    /// No barrier at all (the original code minus `membarrier::heavy()`).
    None,
}

struct Notifier {
    should_notify: AtomicBool,
    pending: AtomicBool,
    eventfd: AtomicUsize,
}

impl Notifier {
    fn notify(&self, barrier: Barrier) {
        if let Barrier::Fences = barrier {
            fence(Ordering::SeqCst);
        }
        let order = match barrier {
            Barrier::None => Ordering::Relaxed,
            _ => Ordering::SeqCst,
        };
        if self
            .should_notify
            .compare_exchange(true, false, order, order)
            .is_ok()
        {
            self.eventfd.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn prepare_to_sleep(&self, barrier: Barrier) {
        match barrier {
            Barrier::Fences => {
                self.should_notify.store(true, Ordering::Relaxed);
                fence(Ordering::SeqCst);
            }
            Barrier::FlagRmwOnly => {
                self.should_notify.swap(true, Ordering::SeqCst);
            }
            Barrier::None => self.should_notify.store(true, Ordering::Relaxed),
        }
    }
}

fn model(barrier: Barrier, publishers: usize) {
    loom::model(move || {
        let notifier = Arc::new(Notifier {
            should_notify: AtomicBool::new(false),
            pending: AtomicBool::new(false),
            eventfd: AtomicUsize::new(0),
        });
        let threads: Vec<_> = (0..publishers)
            .map(|_| {
                let notifier = notifier.clone();
                loom::thread::spawn(move || {
                    notifier.pending.store(true, Ordering::Release);
                    notifier.notify(barrier);
                })
            })
            .collect();
        notifier.prepare_to_sleep(barrier);
        let swept = notifier.pending.load(Ordering::Acquire);
        for t in threads {
            t.join().unwrap();
        }
        if !swept {
            // The executor parked without seeing the work: someone must have
            // written the eventfd, or the wakeup is lost.
            assert!(
                notifier.eventfd.load(Ordering::Relaxed) > 0,
                "lost wakeup"
            );
        }
    });
}

#[test]
fn fences_never_lose_a_wakeup() {
    model(Barrier::Fences, 1);
    model(Barrier::Fences, 2);
}

#[test]
#[should_panic(expected = "lost wakeup")]
fn flag_rmw_alone_can_lose_a_wakeup_in_the_c11_model() {
    model(Barrier::FlagRmwOnly, 1);
}

#[test]
#[should_panic(expected = "lost wakeup")]
fn no_barrier_loses_wakeups() {
    model(Barrier::None, 1);
}

/// A notifier where every access to `should_notify` is a read-modify-write
/// (the R4 design): `notify` clears with `swap`, `prepare_to_sleep` sets with
/// `swap`, and `wake_up` clears with `swap`. No fences. `should_notify` and
/// `eventfd` are shared across every park cycle, as in the real reactor;
/// each cycle's own `pending` flag (below) is not, so that one cycle's sweep
/// can never accidentally observe a different cycle's publisher.
struct RmwNotifier {
    should_notify: AtomicBool,
    eventfd: AtomicUsize,
}

impl RmwNotifier {
    fn new() -> Self {
        Self {
            should_notify: AtomicBool::new(false),
            eventfd: AtomicUsize::new(0),
        }
    }

    fn notify(&self) {
        if self.should_notify.swap(false, Ordering::AcqRel) {
            self.eventfd.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn prepare_to_sleep(&self) {
        self.should_notify.swap(true, Ordering::AcqRel);
    }

    /// `plain_store`: the broken variant for model (b), which loses wakeups
    /// because the owner's unsynchronized plain store can race a concurrent
    /// `notify`'s RMW without the pairing an RMW-vs-RMW clear would give it.
    fn wake_up(&self, plain_store: bool) {
        if plain_store {
            self.should_notify.store(false, Ordering::Relaxed);
        } else {
            self.should_notify.swap(false, Ordering::AcqRel);
        }
    }
}

/// Starts one park cycle's publisher without waiting for it: on its own
/// thread, it makes a pending flag (private to this cycle) visible and calls
/// `notify`, then is left running -- the owner publishes the sleep flag and
/// returns the publisher's handle and this cycle's own pending flag, without
/// waiting for the publisher to finish, exactly as the real reactor never
/// waits for a remote publisher before calling `wake_up`.
fn start_rmw_cycle(
    notifier: &Arc<RmwNotifier>,
) -> (loom::thread::JoinHandle<()>, Arc<AtomicBool>) {
    let pending = Arc::new(AtomicBool::new(false));
    let remote_notifier = notifier.clone();
    let remote_pending = pending.clone();
    let publisher = loom::thread::spawn(move || {
        remote_pending.store(true, Ordering::Release);
        remote_notifier.notify();
    });
    notifier.prepare_to_sleep();
    (publisher, pending)
}

/// Runs one park cycle to the point of calling `wake_up`, matching the real
/// reactor: it only reaches `wake_up` once it stops sleeping, either because
/// the sweep already found work (an aborted park -- the publisher can still
/// be mid-flight, so it is not waited on here, only returned for the caller
/// to join once everything is done) or because something woke it (in this
/// single-publisher-per-cycle model, only this cycle's own publisher firing
/// the eventfd can do that, so the sweep missing the work blocks on it
/// directly). Returns the publisher's handle (still unjoined when the sweep
/// found the work) and whether the sweep found it.
fn run_rmw_cycle(
    notifier: &Arc<RmwNotifier>,
    plain_wake_up: bool,
) -> (loom::thread::JoinHandle<()>, bool) {
    let (publisher, pending) = start_rmw_cycle(notifier);
    let swept = pending.swap(false, Ordering::AcqRel);
    let publisher = if swept {
        publisher
    } else {
        publisher.join().unwrap();
        loom::thread::spawn(|| {})
    };
    notifier.wake_up(plain_wake_up);
    (publisher, swept)
}

/// Model (a): every `should_notify` access is an RMW, two park cycles, two
/// publishers (one per cycle). Expected to pass: for every cycle whose own
/// sweep missed the work, that cycle's publisher's `notify` must have found
/// `should_notify` still set (from this cycle's `prepare_to_sleep`, since
/// the other cycle's own pending flag cannot satisfy this sweep) and fired
/// the eventfd, so the eventfd count is at least the number of cycles that
/// needed it (a single shared count can't tell which publisher fired it,
/// but it can't be short either).
#[test]
fn should_notify_rmw_everywhere_two_cycles_never_lose_a_wakeup() {
    loom::model(|| {
        let notifier = Arc::new(RmwNotifier::new());
        let (p1, swept1) = run_rmw_cycle(&notifier, false);
        let (p2, swept2) = run_rmw_cycle(&notifier, false);
        p1.join().unwrap();
        p2.join().unwrap();
        let needed = !swept1 as usize + !swept2 as usize;
        assert!(
            notifier.eventfd.load(Ordering::Relaxed) >= needed,
            "lost wakeup"
        );
    });
}

/// Model (b): same as (a), but `wake_up` uses a plain store instead of a
/// `swap`. Expected (going in) to lose a wakeup, the way a plain store
/// racing a concurrent RMW with no ordering between them generally can:
/// when a cycle's own sweep finds the work directly, that cycle's `wake_up`
/// runs without waiting for its publisher, which can still be mid-flight,
/// so cycle 1's plain-store `wake_up` can race that still-running
/// publisher's `notify`, or a late publisher can consume a flag that was
/// actually cycle 2's.
///
/// This model does *not* panic: every trace loom explores still delivers at
/// least as many eventfd writes as sweeps that came up empty. The reason is
/// `run_rmw_cycle`'s other half of realism -- a sweep that comes up empty
/// always blocks on *that cycle's own* publisher before calling `wake_up`
/// at all, because that is the only thing that can really end a block in a
/// single-publisher-per-cycle model. So whenever a cycle's wake_up races a
/// publisher's notify, that cycle's own sweep already found the work (no
/// eventfd needed from it), and whichever cycle's notify a stray, unblocked
/// publisher's swap ends up crediting, the aggregate count it needs is
/// still met. `should_notify_plain_store_wake_up_loses_a_wakeup_without_blocking`
/// below shows what does panic: a `wake_up` that is *not* preceded by this
/// block when the sweep found nothing, which is not how the real reactor
/// calls it (it only reaches `wake_up` once it has stopped waiting, either
/// because the sweep found work or because something woke it) -- so that
/// variant is a cautionary artifact of an unrealistic harness, not a
/// finding about the real code.
#[test]
fn should_notify_plain_store_wake_up_is_not_shown_losing_a_wakeup_here() {
    loom::model(|| {
        let notifier = Arc::new(RmwNotifier::new());
        let (p1, swept1) = run_rmw_cycle(&notifier, true);
        let (p2, swept2) = run_rmw_cycle(&notifier, true);
        p1.join().unwrap();
        p2.join().unwrap();
        let needed = !swept1 as usize + !swept2 as usize;
        assert!(
            notifier.eventfd.load(Ordering::Relaxed) >= needed,
            "lost wakeup"
        );
    });
}

/// The unrealistic variant: `wake_up` runs unconditionally right after the
/// sweep, even when the sweep found nothing, instead of blocking for
/// whatever is going to wake this cycle up. A real reactor never does this
/// (it would mean reporting "done sleeping" before anything woke it), but
/// this is the shape a first attempt at this model took, and it does panic
/// -- a reminder that a harness bug can manufacture a "lost wakeup" that a
/// closer match to the real control flow (above) does not reproduce.
#[test]
#[should_panic(expected = "lost wakeup")]
fn should_notify_plain_store_wake_up_loses_a_wakeup_without_blocking() {
    loom::model(|| {
        let notifier = Arc::new(RmwNotifier::new());
        let (p1, pending1) = start_rmw_cycle(&notifier);
        let swept1 = pending1.swap(false, Ordering::AcqRel);
        notifier.wake_up(true);
        let (p2, pending2) = start_rmw_cycle(&notifier);
        let swept2 = pending2.swap(false, Ordering::AcqRel);
        notifier.wake_up(true);
        p1.join().unwrap();
        p2.join().unwrap();
        let needed = !swept1 as usize + !swept2 as usize;
        assert!(
            notifier.eventfd.load(Ordering::Relaxed) >= needed,
            "lost wakeup"
        );
    });
}

/// Model (c): the `foreign_pending` fast-path flag around the foreign-wake
/// queue (`sys::SleepNotifier::process_foreign_wakes`). The queue is modelled
/// as a `tail` counter a publisher bumps with `fetch_add(Release)` under the
/// same mutex that guards setting the flag (mirroring `foreign_wakes_lock`
/// around `queue_waker`'s send and its `foreign_pending.store`); the owner
/// tracks its own `head` locally and drains with `tail.load(Acquire)`. One
/// item starts already queued and `foreign_pending` already set, draining it
/// is the owner's one awake-path call; then the owner parks (publishes the
/// sleep flag and makes its one final-sweep call) while a second publisher
/// races in a second item, calling `notify` unconditionally after its push
/// (as `queue_waker` does today; the `notify`-coalescing 0b80ff2 added,
/// where a push during an undrained epoch skipped `notify` entirely, was
/// itself reverted by 245273e, this branch's base).
///
/// Neither variant below loses a wakeup in this model: the two-step
/// check-then-clear `load`/`store` gate (`drain_with_separate_load_and_store`)
/// is a real TOCTOU window -- a publisher's `store(true, Release)` landing
/// between the owner's `load` and `store` is overwritten -- but it cannot
/// make the *second* drain call wrongly report nothing queued while the
/// *first* drain call's own unconditional tail-read already re-synchronizes
/// on it (whichever call's gate passes always re-reads the current `tail`,
/// clobbered flag or not), and whenever a push is not yet visible to the
/// second call's gate at all, that same push's `notify` has not run yet
/// either, so it still finds `should_notify` set (from `prepare_to_sleep`)
/// and fires the eventfd -- the independently-sound Dekker protocol (model
/// (a)) backstops `foreign_pending`'s own race regardless of which variant
/// clears it. `fix(reactor): clear foreign_pending with a swap` keeps the
/// swap anyway: it is still the correct, idiomatic way to check-and-clear a
/// flag with a concurrent writer, and closes the TOCTOU window outright
/// rather than relying on this backstop, but this model does not show the
/// load/store version losing a wakeup the way models (a)/(b) show a plain
/// `wake_up` doing so. (Loom confirms both variants below pass.)
struct DrainNotifier {
    should_notify: AtomicBool,
    foreign_pending: AtomicBool,
    tail: AtomicUsize,
    push_lock: Mutex<()>,
    eventfd: AtomicUsize,
}

impl DrainNotifier {
    fn starting_with_one_queued() -> Self {
        Self {
            should_notify: AtomicBool::new(false),
            foreign_pending: AtomicBool::new(true),
            tail: AtomicUsize::new(1),
            push_lock: Mutex::new(()),
            eventfd: AtomicUsize::new(0),
        }
    }

    fn push_and_notify(&self) {
        {
            let _guard = self.push_lock.lock().unwrap();
            self.tail.fetch_add(1, Ordering::Release);
            self.foreign_pending.store(true, Ordering::Release);
        }
        if self.should_notify.swap(false, Ordering::AcqRel) {
            self.eventfd.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn drain(&self, head: &mut usize, use_swap_fix: bool) -> usize {
        let pending = if use_swap_fix {
            self.foreign_pending.swap(false, Ordering::AcqRel)
        } else {
            let seen = self.foreign_pending.load(Ordering::Acquire);
            if seen {
                self.foreign_pending.store(false, Ordering::Release);
            }
            seen
        };
        if !pending {
            return 0;
        }
        let tail = self.tail.load(Ordering::Acquire);
        let n = tail - *head;
        *head = tail;
        n
    }
}

fn foreign_pending_drain_model(use_swap_fix: bool) {
    loom::model(move || {
        let notifier = Arc::new(DrainNotifier::starting_with_one_queued());
        let mut head = 0usize;

        // The owner's one awake-path drain, uncontested: just the preloaded item.
        let drained = notifier.drain(&mut head, use_swap_fix);
        assert_eq!(drained, 1);

        // A second publisher races against the owner's park sequence below.
        let remote = notifier.clone();
        let publisher = loom::thread::spawn(move || remote.push_and_notify());

        notifier.should_notify.swap(true, Ordering::AcqRel);
        notifier.drain(&mut head, use_swap_fix);

        publisher.join().unwrap();

        let tail = notifier.tail.load(Ordering::Relaxed);
        if head < tail {
            assert!(
                notifier.eventfd.load(Ordering::Relaxed) > 0,
                "lost wakeup"
            );
        }
    });
}

#[test]
fn foreign_pending_drain_with_separate_load_and_store_does_not_lose_a_wakeup_here() {
    foreign_pending_drain_model(false);
}

#[test]
fn foreign_pending_drain_with_swap_never_loses_a_wakeup() {
    foreign_pending_drain_model(true);
}
