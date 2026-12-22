"""Demand-priority I/O with deadline ordering and cancellable queued prefetch."""
import itertools
import queue
import threading
import weakref
from concurrent.futures import Future


class IOQueue:
    def __init__(self, workers):
        self.queue = queue.PriorityQueue()
        self.sequence = itertools.count()
        self.tasks = {}
        self.lock = threading.Lock()
        self.closed = False
        self.threads = [threading.Thread(target=self._worker, name="mesh-io-%d" % i, daemon=True)
                        for i in range(workers)]
        for thread in self.threads:
            thread.start()

    def submit(self, function, *args, priority=0, deadline=0):
        with self.lock:
            if self.closed:
                raise RuntimeError("I/O queue closed")
            future = Future()
            task = [function, args, 0]
            self.tasks[future] = task
            self.queue.put((priority, deadline, next(self.sequence), 0, weakref.ref(future)))
            return future

    def promote(self, future):
        with self.lock:
            task = self.tasks.get(future)
            if task is None or future.running() or future.done():
                return False
            task[2] += 1
            self.queue.put((0, 0, next(self.sequence), task[2], weakref.ref(future)))
            return True

    def _worker(self):
        while True:
            _, _, _, version, reference = self.queue.get()
            if reference is None:
                return
            future = reference()
            if future is None:
                continue
            with self.lock:
                task = self.tasks.get(future)
                if task is None or task[2] != version:
                    continue
                del self.tasks[future]
                run = future.set_running_or_notify_cancel()
            if not run:
                continue
            function, args, _ = task
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)
            # An idle I/O thread must not retain its previous multi-MiB result.
            future = function = args = task = None

    def shutdown(self, wait=True):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for _ in self.threads:
                self.queue.put((99, 0, next(self.sequence), 0, None))
        if wait:
            for thread in self.threads:
                thread.join()
