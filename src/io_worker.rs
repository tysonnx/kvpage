use crate::error::{Error, Result};
use crate::segment::DiskLocation;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct QueueState<T> {
    slots: Box<[Option<T>]>,
    head: usize,
    tail: usize,
    len: usize,
    shutdown: bool,
}

pub struct RingQueue<T> {
    state: Mutex<QueueState<T>>,
    ready: Condvar,
}

impl<T> RingQueue<T> {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::InvalidInput("ring queue capacity must be nonzero"));
        }
        let slots = std::iter::repeat_with(|| None)
            .take(capacity)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            state: Mutex::new(QueueState {
                slots,
                head: 0,
                tail: 0,
                len: 0,
                shutdown: false,
            }),
            ready: Condvar::new(),
        })
    }

    pub fn try_push(&self, item: T) -> std::result::Result<(), T> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.shutdown || state.len == state.slots.len() {
            return Err(item);
        }
        let tail = state.tail;
        // the mutex publishes the slot before the worker observes the updated tail.
        state.slots[tail] = Some(item);
        state.tail = (tail + 1) % state.slots.len();
        state.len += 1;
        self.ready.notify_one();
        Ok(())
    }

    pub fn try_pop(&self) -> Option<T> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::take_item(&mut state)
    }

    fn pop(&self) -> Option<T> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.len == 0 && !state.shutdown {
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if state.len == 0 {
            return None;
        }
        Self::take_item(&mut state)
    }

    fn take_item(state: &mut QueueState<T>) -> Option<T> {
        if state.len == 0 {
            return None;
        }
        let head = state.head;
        let item = state.slots[head].take();
        state.head = (head + 1) % state.slots.len();
        state.len -= 1;
        item
    }

    fn shutdown(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.shutdown = true;
        self.ready.notify_all();
    }

    pub fn len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug)]
pub struct PrefetchBlock {
    pub shard_id: u32,
    pub block_id: u32,
    pub disk_loc: DiskLocation,
}

#[derive(Debug)]
pub struct SpillBlock {
    pub shard_id: u32,
    pub block_id: u32,
    pub content_hash: u64,
    pub payload: Vec<u8>,
}

#[derive(Debug)]
pub enum IoJob {
    PrefetchBlock(PrefetchBlock),
    SpillBlock(SpillBlock),
}

pub(crate) struct Completion {
    result: Mutex<Option<Result<()>>>,
    finished: Condvar,
}

impl Completion {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            finished: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<()>) {
        let mut state = self
            .result
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *state = Some(result);
        self.finished.notify_all();
    }

    pub(crate) fn wait(&self) -> Result<()> {
        let mut state = self
            .result
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.is_none() {
            state = self
                .finished
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.as_ref().expect("completion result invariant").clone()
    }
}

struct QueuedJob {
    job: IoJob,
    completion: Arc<Completion>,
}

pub struct IoWorker {
    queue: Arc<RingQueue<QueuedJob>>,
    thread: Option<JoinHandle<()>>,
}

impl IoWorker {
    pub(crate) fn new<F>(capacity: usize, mut handler: F) -> Result<Self>
    where
        F: FnMut(IoJob) -> Result<()> + Send + 'static,
    {
        let queue = Arc::new(RingQueue::<QueuedJob>::new(capacity)?);
        let worker_queue = Arc::clone(&queue);
        let thread = thread::Builder::new()
            .name("kvpage-io".to_owned())
            .spawn(move || {
                while let Some(queued) = worker_queue.pop() {
                    let result = handler(queued.job);
                    queued.completion.complete(result);
                }
            })
            .map_err(|_| Error::InvalidState("cannot start io worker"))?;
        Ok(Self {
            queue,
            thread: Some(thread),
        })
    }

    pub(crate) fn try_submit(&self, job: IoJob) -> std::result::Result<Arc<Completion>, IoJob> {
        let completion = Arc::new(Completion::new());
        match self.queue.try_push(QueuedJob {
            job,
            completion: Arc::clone(&completion),
        }) {
            Ok(()) => Ok(completion),
            Err(queued) => Err(queued.job),
        }
    }
}

impl Drop for IoWorker {
    fn drop(&mut self) {
        self.queue.shutdown();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
