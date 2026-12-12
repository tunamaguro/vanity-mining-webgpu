//! Waiting for this crate's futures outside the browser.

use std::pin::pin;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker};

/// Runs `future` to completion on the current thread.
///
/// Not in the browser, where the thread must not block; the page awaits the futures through
/// wasm-bindgen-futures instead.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let signal = Arc::new(Signal::default());
    let waker = Waker::from(Arc::clone(&signal));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        signal.wait();
    }
}

// Not thread::park and unpark: whatever the future calls may park this thread too and use up the
// wakeup, after which block_on would sleep forever.
#[derive(Default)]
struct Signal {
    woken: Mutex<bool>,
    condvar: Condvar,
}

impl Signal {
    fn wait(&self) {
        let woken = self.woken.lock().unwrap_or_else(PoisonError::into_inner);
        let mut woken = self
            .condvar
            .wait_while(woken, |woken| !*woken)
            .unwrap_or_else(PoisonError::into_inner);
        *woken = false;
    }
}

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        *self.woken.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.condvar.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// On a thread of its own, so that a block_on that never returns fails the test instead of
    /// hanging it.
    fn within_seconds<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || sender.send(f()));
        receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("block_on did not return")
    }

    #[test]
    fn returns_the_output_of_a_ready_future() {
        assert_eq!(block_on(async { 42 }), 42);
    }

    #[test]
    fn returns_once_another_thread_wakes_it() {
        within_seconds(|| {
            let done = Arc::new(AtomicBool::new(false));
            let mut started = false;
            block_on(poll_fn(|cx| {
                if done.load(Ordering::Acquire) {
                    return Poll::Ready(());
                }
                if !started {
                    started = true;
                    let (done, waker) = (Arc::clone(&done), cx.waker().clone());
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(10));
                        done.store(true, Ordering::Release);
                        waker.wake();
                    });
                }
                Poll::Pending
            }));
        });
    }

    #[test]
    fn keeps_a_wake_when_the_future_parks_the_thread() {
        within_seconds(|| {
            let mut polls = 0;
            block_on(poll_fn(|cx| {
                polls += 1;
                if polls > 1 {
                    return Poll::Ready(());
                }
                cx.waker().wake_by_ref();
                thread::park_timeout(Duration::from_millis(10));
                Poll::Pending
            }));
        });
    }
}
