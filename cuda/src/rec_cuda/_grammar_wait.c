#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <time.h>

uint64_t grammar_wait_request(const uint64_t *request, uint64_t previous, const uint32_t *stop) {
    const struct timespec delay = {0, 50000};
    for (;;) {
        uint64_t value = __atomic_load_n(request, __ATOMIC_ACQUIRE);
        if (value != previous) return value;
        if (__atomic_load_n(stop, __ATOMIC_ACQUIRE)) return previous;
        nanosleep(&delay, 0);
    }
}

uint64_t grammar_read(const uint64_t *value) {
    return __atomic_load_n(value, __ATOMIC_ACQUIRE);
}

void grammar_publish(uint64_t *value, uint64_t ticket) {
    __atomic_store_n(value, ticket, __ATOMIC_RELEASE);
}

void grammar_stop(uint32_t *value, uint32_t stop) {
    __atomic_store_n(value, stop, __ATOMIC_RELEASE);
}

void grammar_drain(const uint64_t *request, const uint64_t *ack) {
    const struct timespec delay = {0, 50000};
    const uint64_t target = __atomic_load_n(request, __ATOMIC_ACQUIRE);
    while (__atomic_load_n(ack, __ATOMIC_ACQUIRE) != target) nanosleep(&delay, 0);
}
