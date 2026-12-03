import threading
from collections import deque


class Admission:
    def __init__(self, capacity=9):
        self.slots = threading.BoundedSemaphore(capacity)
        self.condition = threading.Condition()
        self.waiters = deque()
        self.active = False

    def acquire(self, cancelled):
        ticket = object()
        with self.condition:
            self.waiters.append(ticket)
            granted = False
            try:
                while True:
                    if cancelled():
                        return False
                    if not self.active and self.waiters[0] is ticket:
                        self.waiters.popleft()
                        self.active = granted = True
                        return True
                    self.condition.wait(0.05)
            finally:
                if not granted:
                    self.waiters.remove(ticket)
                    self.condition.notify_all()

    def release(self):
        with self.condition:
            self.active = False
            self.condition.notify_all()

    def wait(self):
        with self.condition:
            while self.active or self.waiters:
                self.condition.wait()
