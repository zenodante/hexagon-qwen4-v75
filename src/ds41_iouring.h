#ifndef DS41_IOURING_H
#define DS41_IOURING_H

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

/* Zero-dependency bare-metal Linux io_uring reader for O_DIRECT NVMe expert slices. */

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef IORING_SETUP_SQPOLL
#define IORING_SETUP_SQPOLL (1U << 1)
#endif
#ifndef IORING_SETUP_SQ_AFF
#define IORING_SETUP_SQ_AFF (1U << 2)
#endif
#ifndef IORING_SQ_NEED_WAKEUP
#define IORING_SQ_NEED_WAKEUP (1U << 0)
#endif
#ifndef IORING_ENTER_SQ_WAKEUP
#define IORING_ENTER_SQ_WAKEUP (1U << 1)
#endif

typedef struct {
    int ring_fd;
    int sqpoll;
    uint32_t sq_entries;
    uint32_t cq_entries;
    uint32_t sq_mask;
    uint32_t cq_mask;

    void *sq_ptr;
    size_t sq_ring_sz;
    void *cq_ptr;
    size_t cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_flags;
    uint32_t *sq_array;
    uint32_t *cq_head;
    uint32_t *cq_tail;
    struct io_uring_cqe *cqes;

    uint32_t sq_pending;
} ds41_uring_t;

static inline int ds41_uring_init_ex(ds41_uring_t *r, uint32_t entries, int try_sqpoll, int sq_cpu) {
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;

    struct io_uring_params p;
    int fd = -1;
    if (try_sqpoll) {
        memset(&p, 0, sizeof(p));
        p.flags = IORING_SETUP_SQPOLL | (sq_cpu >= 0 ? IORING_SETUP_SQ_AFF : 0u);
        if (sq_cpu >= 0) p.sq_thread_cpu = (uint32_t)sq_cpu;
        p.sq_thread_idle = 2000u; /* 2 s spin before kernel SQ thread sleeps */
        fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (fd >= 0) {
            r->sqpoll = 1;
        } else if (sq_cpu >= 0) {
            memset(&p, 0, sizeof(p));
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2000u;
            fd = (int)syscall(__NR_io_uring_setup, entries, &p);
            if (fd >= 0) r->sqpoll = 1;
        }
    }
    if (fd < 0) {
        memset(&p, 0, sizeof(p));
        fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return -errno;
        r->sqpoll = 0;
    }
    r->ring_fd = fd;
    r->sq_entries = p.sq_entries;
    r->cq_entries = p.cq_entries;

    size_t sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_sz > sq_sz) sq_sz = cq_sz;
        cq_sz = sq_sz;
    }

    void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        int e = -errno;
        close(fd);
        r->ring_fd = -1;
        return e;
    }
    void *cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            int e = -errno;
            munmap(sq_ptr, sq_sz);
            close(fd);
            r->ring_fd = -1;
            return e;
        }
    }

    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(
        NULL, sqes_sz, PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        int e = -errno;
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        munmap(sq_ptr, sq_sz);
        close(fd);
        r->ring_fd = -1;
        return e;
    }

    r->sq_ptr = sq_ptr;
    r->sq_ring_sz = sq_sz;
    r->cq_ptr = cq_ptr;
    r->cq_ring_sz = cq_sz;
    r->sqes = sqes;
    r->sqes_sz = sqes_sz;

    r->sq_head  = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.head);
    r->sq_tail  = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
    r->sq_flags = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.flags);
    r->sq_mask  = *(uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
    r->sq_array = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);

    r->cq_head  = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
    r->cq_tail  = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
    r->cq_mask  = *(uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
    r->cqes     = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
    return 0;
}

static inline int ds41_uring_init(ds41_uring_t *r, uint32_t entries) {
    return ds41_uring_init_ex(r, entries, 0, -1);
}

static inline void ds41_uring_destroy(ds41_uring_t *r) {
    if (r->sqes) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ptr && r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cq_ring_sz);
    if (r->sq_ptr) munmap(r->sq_ptr, r->sq_ring_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;
}

/* Queue a pread operation (buf and off/len must be 4 KiB-aligned for O_DIRECT). */
static inline int ds41_uring_prep_read(ds41_uring_t *r, int fd, void *buf,
                                       uint32_t len, uint64_t off, uint64_t user_data) {
    uint32_t tail = *r->sq_tail;
    uint32_t head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
    if ((tail - head) >= r->sq_entries) return -EAGAIN;

    uint32_t idx = tail & r->sq_mask;
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = IORING_OP_READ;
    sqe->fd        = fd;
    sqe->off       = off;
    sqe->addr      = (uint64_t)(uintptr_t)buf;
    sqe->len       = len;
    sqe->user_data = user_data;

    r->sq_array[idx] = idx;
    __atomic_store_n(r->sq_tail, tail + 1u, __ATOMIC_RELEASE);
    r->sq_pending++;
    return 0;
}

static inline int ds41_uring_submit(ds41_uring_t *r, uint32_t min_complete) {
    if (r->sqpoll) {
        r->sq_pending = 0;
        uint32_t sfl = __atomic_load_n(r->sq_flags, __ATOMIC_ACQUIRE);
        uint32_t efl = (min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u) |
                       ((sfl & IORING_SQ_NEED_WAKEUP) ? IORING_ENTER_SQ_WAKEUP : 0u);
        if (efl == 0u) return 0; /* ZERO-syscall submit: kernel SQPOLL thread on A55 consumes SQ immediately! */
        int ret = (int)syscall(__NR_io_uring_enter, r->ring_fd, 0u,
                               min_complete, efl, NULL, (size_t)0);
        return ret < 0 ? -errno : ret;
    }
    uint32_t to_submit = r->sq_pending;
    uint32_t flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u;
    int ret = (int)syscall(__NR_io_uring_enter, r->ring_fd, to_submit,
                           min_complete, flags, NULL, (size_t)0);
    if (ret < 0) return -errno;
    if ((uint32_t)ret <= r->sq_pending) r->sq_pending -= (uint32_t)ret;
    else r->sq_pending = 0;
    return ret;
}

static inline int ds41_uring_peek_cqe(ds41_uring_t *r, uint64_t *user_data, int32_t *res) {
    uint32_t head = *r->cq_head;
    uint32_t tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
    if (head == tail) return 0;
    struct io_uring_cqe *cqe = &r->cqes[head & r->cq_mask];
    if (user_data) *user_data = cqe->user_data;
    if (res) *res = cqe->res;
    __atomic_store_n(r->cq_head, head + 1u, __ATOMIC_RELEASE);
    return 1;
}

static inline int ds41_uring_wait_cqe(ds41_uring_t *r, uint64_t *user_data, int32_t *res) {
    while (!ds41_uring_peek_cqe(r, user_data, res)) {
        int ret = ds41_uring_submit(r, 1u);
        if (ret < 0 && ret != -EINTR) return ret;
    }
    return 1;
}

#endif /* DS41_IOURING_H */
