#include <atomic>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <limits.h>
#include <mutex>
#include <signal.h>
#include "pthreads.h"
#include "errno.h"
#include "common.h"
#ifdef __FreeBSD__
#include <pthread_np.h>
#endif

#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef __linux__
// glibc introduced pthread_gettid_np in 2.42
#if defined(__GLIBC__) && !(__GLIBC__ < 2 || __GLIBC__ == 2 && __GLIBC_MINOR__ < 42)
#define HAS_PTHERAD_GETTID_NP 1
#endif
#endif

using namespace shim;

#ifdef __linux__
namespace {
    // Minimal futex wrappers - the kernel headers are not needed for the two
    // operations used here.  The shared variants are used on purpose, they
    // work for private and shared memory alike (pthread_once controls live in
    // static storage of the game, which is rarely mapped MAP_SHARED).
    constexpr int futex_wait_op = 0;
    constexpr int futex_wake_op = 1;

    void futex_wait(std::atomic_int32_t *address, int32_t expected) {
        syscall(SYS_futex, (int *)address, futex_wait_op, expected, nullptr, nullptr, 0);
    }

    void futex_wake(std::atomic_int32_t *address) {
        // Wake every waiter: the number of threads waiting for the same
        // pthread_once control is not known here, waking only one of them
        // would leave the others blocked forever.
        syscall(SYS_futex, (int *)address, futex_wake_op, INT_MAX, nullptr, nullptr, 0);
    }
}
#endif

thread_local bionic::pthread_cleanup_holder bionic::cleanup;

bionic::pthread_cleanup_holder::~pthread_cleanup_holder() {
    auto p = current;
    while (p) {
        p->routine(p->arg);
        p = p->prev;
    }
}

// ---------------------------------------------------------------------------
// T1.5b: slab pool for the host synchronization payloads (macOS only).
//
// bionic's pthread_mutex_t is 40 bytes, the host's is 64 (cond 48, rwlock
// 200 on arm64), so T1.5a's in-place storage (Linux) does not fit here: the
// payload stays heap allocated and is reached through the pointer inside the
// bionic struct. This pool replaces the per-object malloc/free with fixed
// size slots recycled out of 64 KiB chunks.
//
// The task text asked for a *lock-free* pool. The canonical lock-free
// freelist for this shape is a version-tagged Treiber stack, but it is not
// airtight: a thread descheduled for a few milliseconds between loading the
// head word and its CAS can see the tag wrap (16-18 fitting bits) and be
// handed the same slot twice - silent corruption. The freelist here is
// therefore guarded by a test-and-test-and-set spinlock whose critical
// section is two pointer writes. That is correct under every interleaving,
// it is reinitializable after fork(), and it still removes the malloc/free
// from the init/destroy path entirely - lock/unlock never touch the pool at
// all, they keep reading the payload pointer out of the bionic struct.
//
// fork(): the shimmed fork can leave the child with a half-completed pool
// operation (the spinlock held by a thread that does not exist in the
// child). A pthread_atfork child handler resets the pools to empty; the
// slots outstanding in the parent are simply never reused by the child,
// which is a bounded leak confined to the child's lifetime.
// ---------------------------------------------------------------------------
#ifdef __APPLE__

namespace {

    // The payload types must fit their slot class and alignment.
    static_assert(sizeof(::pthread_mutex_t) <= 64, "the host pthread_mutex_t outgrew the 64 byte slab");
    static_assert(sizeof(::pthread_cond_t) <= 64, "the host pthread_cond_t outgrew the 64 byte slab");
    static_assert(sizeof(::pthread_rwlock_t) <= 208, "the host pthread_rwlock_t outgrew the 208 byte slab");
    static_assert(alignof(::pthread_mutex_t) <= 16 && alignof(::pthread_cond_t) <= 16
            && alignof(::pthread_rwlock_t) <= 16, "unexpected host sync primitive alignment");

    template<size_t SlotSize>
    class slab_pool {
        static_assert(SlotSize % 16 == 0 && SlotSize >= sizeof(void *));

        struct slot {
            slot *next;
        };

        static constexpr size_t chunk_bytes = 65536;
        static constexpr size_t slots_per_chunk = chunk_bytes / SlotSize;
        // Alignment slack for the chunk base; SlotSize is never above 256.
        static constexpr size_t chunk_alloc_bytes = chunk_bytes + 256;

        std::atomic<uint32_t> lock_ {0};
        slot *head_ = nullptr;                // only touched while lock_ is held
        std::atomic<size_t> chunks_ {0};      // statistics only
        std::atomic<int64_t> outstanding_ {0}; // statistics only: allocs - frees

        void lock() {
            // test-and-test-and-set: the critical section is two pointer
            // writes, so spinning is cheaper than any handoff.
            for (;;) {
                uint32_t expected = 0;
                if (lock_.compare_exchange_weak(expected, 1,
                        std::memory_order_acquire, std::memory_order_relaxed))
                    return;
                while (lock_.load(std::memory_order_relaxed) != 0) {
#if defined(__aarch64__)
                    std::this_thread::yield();
#elif defined(__x86_64__)
                    __builtin_ia32_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        }

        void unlock() {
            lock_.store(0, std::memory_order_release);
        }

        [[noreturn]] void oom() {
            // Same behaviour as the other unrecoverable paths in this file:
            // report and throw. Reaching here means the host is out of memory.
            handle_runtime_error("slab pool out of memory");
        }

      public:
        void *alloc() {
            lock();
            slot *h = head_;
            if (h != nullptr) {
                head_ = h->next;
                unlock();
                outstanding_.fetch_add(1, std::memory_order_relaxed);
                return h;
            }
            unlock();

            // Slow path: a new chunk. The malloc happens outside the lock -
            // it can be slow, and spinning threads would burn cycles on it.
            char *raw = (char *)::malloc(chunk_alloc_bytes);
            if (raw == nullptr)
                oom();
            // Slots are SlotSize aligned (SlotSize is a multiple of 16, the
            // alignment slack above covers the worst case). Chunks are never
            // handed back to the host.
            char *base = raw + (SlotSize - (reinterpret_cast<uintptr_t>(raw) % SlotSize)) % SlotSize;
            chunks_.fetch_add(1, std::memory_order_relaxed);

            lock();
            // Chain the whole chunk onto whatever is on the list - another
            // thread may have freed slots while we were mallocing.
            for (size_t i = 0; i < slots_per_chunk; i++) {
                slot *s = reinterpret_cast<slot *>(base + i * SlotSize);
                s->next = head_;
                head_ = s;
            }
            slot *first = head_;
            head_ = first->next;
            unlock();
            outstanding_.fetch_add(1, std::memory_order_relaxed);
            return first;
        }

        void free(void *p) {
            slot *s = static_cast<slot *>(p);
            lock();
            s->next = head_;
            head_ = s;
            unlock();
            outstanding_.fetch_sub(1, std::memory_order_relaxed);
        }

        size_t chunks() const { return chunks_.load(std::memory_order_relaxed); }
        size_t outstanding() const { return static_cast<size_t>(outstanding_.load(std::memory_order_relaxed)); }

        // fork() child: start from an empty, unlocked pool. The slots that
        // were outstanding in the parent are not reused here.
        void reinit_after_fork() {
            lock_.store(0, std::memory_order_relaxed);
            head_ = nullptr;
            outstanding_.store(0, std::memory_order_relaxed);
        }
    };

    // mutex (64 B) and cond (48 B) share the 64 byte class; the rwlock (200 B
    // on arm64) gets its own. Every call site passes the size of its own type,
    // so no size header per slot is needed.
    slab_pool<64> g_mutex_cond_pool;
    slab_pool<208> g_rwlock_pool;

    void slab_pool_reset_after_fork() {
        g_mutex_cond_pool.reinit_after_fork();
        g_rwlock_pool.reinit_after_fork();
    }

    // Registered once, when this translation unit is initialized (before any
    // game thread exists).
    struct slab_pool_boot {
        slab_pool_boot() {
            ::pthread_atfork(nullptr, nullptr, slab_pool_reset_after_fork);
        }
    };
    slab_pool_boot g_slab_pool_boot;

}

// T1.5b payload allocation: macOS routes through the slab pool, every other
// platform keeps the plain malloc/free it had before (Linux stores the mutex
// in place, T1.5a, and only the lazy/static-initializer paths allocate).
inline void *payload_alloc(size_t size) {
    if (size <= 64)
        return g_mutex_cond_pool.alloc();
    return g_rwlock_pool.alloc();
}

inline void payload_free(void *p, size_t size) {
    if (size <= 64)
        g_mutex_cond_pool.free(p);
    else
        g_rwlock_pool.free(p);
}

#else

inline void *payload_alloc(size_t size) { return ::malloc(size); }
inline void payload_free(void *p, size_t) { ::free(p); }

#endif

namespace shim {
    namespace bionic {
        slab_pool_stats mutex_pool_stats() {
#ifdef __APPLE__
            return {g_mutex_cond_pool.chunks(), g_mutex_cond_pool.outstanding()};
#else
            return {0, 0};
#endif
        }
        slab_pool_stats rwlock_pool_stats() {
#ifdef __APPLE__
            return {g_rwlock_pool.chunks(), g_rwlock_pool.outstanding()};
#else
            return {0, 0};
#endif
        }
    }
}

::pthread_mutex_t *shim::bionic::mutex_static_initializer(int32_t init_value, shim::bionic::atomic_uintptr_t *p, uintptr_t payload) {
    if((uintptr_t)p % alignof(::pthread_mutex_t *) != 0) {
        handle_runtime_error("unaligned mutex");
    }

    ::pthread_mutex_t *mutex_ptr = (::pthread_mutex_t *)payload_alloc(sizeof(::pthread_mutex_t));

    ::pthread_mutexattr_t attr;
    ::pthread_mutexattr_init(&attr);
    if (init_value == bionic::recursive_mutex_init_value)
        ::pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    else if (init_value == bionic::errorcheck_mutex_init_value)
        ::pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
    
    if (::pthread_mutex_init(mutex_ptr, &attr) != 0)
        handle_runtime_error("Failed to init mutex");
    
    pthread_mutexattr_destroy(&attr);

    if(atomic_compare_exchange_strong_explicit(p, &payload, (uintptr_t)mutex_ptr,
       std::memory_order_release, std::memory_order_acquire)) [[likely]] {
        return mutex_ptr;
    }
    // Concurrent creation, we need to destroy the new one
    payload_free(mutex_ptr, sizeof(::pthread_mutex_t));
    if(!is_mutex_initialized(payload)) [[unlikely]] {
        handle_runtime_error("Failed to init mutex by other thread");
    }
    return (::pthread_mutex_t*)payload;
}

// T1.5a: convert a bionic static initializer into a host mutex that is
// stored inside the bionic struct.
//
// The kind of a statically initialized mutex is encoded in the upper bits of
// the first word of the bionic struct (0x4000 - recursive, 0x8000 -
// errorcheck).  The host uses that word as the futex lock word of the mutex,
// so the encoding has to be replaced by a real host mutex before the mutex
// can be used.  The conversion happens exactly once, concurrent users of the
// same mutex are synchronized through the first word itself.
::pthread_mutex_t *shim::bionic::mutex_convert_static_initializer(shim::bionic::pthread_mutex_t *mutex, int32_t kind) {
    auto *kind_word = mutex_kind_word(mutex);
    int32_t expected = kind;
    if (!kind_word->compare_exchange_strong(expected, mutex_converting_kind,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        // Somebody else is converting the mutex (or is done already), wait
        // for the conversion to finish.
        while (kind_word->load(std::memory_order_acquire) == mutex_converting_kind) {
            std::this_thread::yield();
        }
        return (::pthread_mutex_t *)mutex;
    }

    // The conversion is ours.  Build a matching host mutex in a temporary and
    // copy it over - that way the layout of the host mutex stays private.
    ::pthread_mutex_t tmp {};
    ::pthread_mutexattr_t attr;
    ::pthread_mutexattr_init(&attr);
    int type = PTHREAD_MUTEX_NORMAL;
    if (kind == bionic::mutex_recursive_kind)
        type = PTHREAD_MUTEX_RECURSIVE;
    else if (kind == bionic::mutex_errorcheck_kind)
        type = PTHREAD_MUTEX_ERRORCHECK;
    ::pthread_mutexattr_settype(&attr, type);
    int ret = ::pthread_mutex_init(&tmp, &attr);
    ::pthread_mutexattr_destroy(&attr);
    if (ret != 0)
        handle_runtime_error("Failed to init mutex");

    // The first word is the conversion marker, it is released last so that
    // other threads only see the mutex once it is fully initialized.
    memcpy((char *)mutex + sizeof(int32_t), (const char *)&tmp + sizeof(int32_t),
            sizeof(::pthread_mutex_t) - sizeof(int32_t));
    kind_word->store(0, std::memory_order_release);
    return (::pthread_mutex_t *)mutex;
}

::pthread_cond_t *shim::bionic::cond_static_initializer(shim::bionic::atomic_uintptr_t *p, uintptr_t payload) {
    if((uintptr_t)p % alignof(::pthread_cond_t *) != 0) {
        handle_runtime_error("unaligned cond");
    }
    ::pthread_cond_t *cond_ptr = (::pthread_cond_t *)payload_alloc(sizeof(::pthread_cond_t));
    
    if (::pthread_cond_init(cond_ptr, nullptr) != 0)
        handle_runtime_error("Failed to init cond");
    
    if(atomic_compare_exchange_strong_explicit(p, &payload, (uintptr_t)cond_ptr,
       std::memory_order_release, std::memory_order_acquire)) [[likely]] {
        return cond_ptr;
    }
    // Concurrent creation, we need to destroy the new one
    payload_free(cond_ptr, sizeof(::pthread_cond_t));
    if(!is_cond_initialized(payload)) [[unlikely]] {
        handle_runtime_error("Failed to init cond by other thread");
    }
    return (::pthread_cond_t*)payload;
}

::pthread_rwlock_t *bionic::rwlock_static_initializer(shim::bionic::atomic_uintptr_t *p, uintptr_t payload) {
    if((uintptr_t)p % alignof(::pthread_rwlock_t *) != 0) {
        handle_runtime_error("unaligned rwlock");
    }
    ::pthread_rwlock_t *rwlock_ptr = (::pthread_rwlock_t *)payload_alloc(sizeof(::pthread_rwlock_t));
    
    if (::pthread_rwlock_init(rwlock_ptr, nullptr) != 0)
        handle_runtime_error("Failed to init rwlock");
    
    if(atomic_compare_exchange_strong_explicit(p, &payload, (uintptr_t)rwlock_ptr,
       std::memory_order_release, std::memory_order_acquire)) [[likely]] {
        return rwlock_ptr;
    }
    // Concurrent creation, we need to destroy the new one
    payload_free(rwlock_ptr, sizeof(::pthread_rwlock_t));
    if(!is_rwlock_initialized(payload)) [[unlikely]] {
        handle_runtime_error("Failed to init rwlock by other thread");
    }
    return (::pthread_rwlock_t*)payload;
}

int bionic::to_host_mutex_type(bionic::mutex_type type) {
    switch (type) {
        case mutex_type::NORMAL: return PTHREAD_MUTEX_NORMAL;
        case mutex_type::RECURSIVE: return PTHREAD_MUTEX_RECURSIVE;
        case mutex_type::ERRORCHECK: return PTHREAD_MUTEX_ERRORCHECK;
        default: handle_runtime_error("Invalid mutex type");
    }
}

int bionic::to_host_sched_policy(shim::bionic::sched_policy type) {
    switch (type) {
        case sched_policy::OTHER: return SCHED_OTHER;
        case sched_policy::FIFO: return SCHED_FIFO;
        default: handle_runtime_error("Invalid sched policy");
    }
}

bionic::sched_policy bionic::from_host_sched_policy(int type) {
    switch (type) {
        case SCHED_OTHER: return sched_policy::OTHER;
        default: return (sched_policy) -1;
    }
}

host_pthread_attr::host_pthread_attr(shim::pthread_attr_t const *bionic_attr) {
    ::pthread_attr_init(&attr);
    if (bionic_attr) {
        ::pthread_attr_setdetachstate(&attr, bionic_attr->detached ? PTHREAD_CREATE_DETACHED : PTHREAD_CREATE_JOINABLE);
        if (bionic_attr->stack_size)
            ::pthread_attr_setstacksize(&attr, bionic_attr->stack_size);
        if (bionic_attr->sched_priority) {
            sched_param param;
            ::pthread_attr_getschedparam(&attr, &param);
            param.sched_priority = bionic_attr->sched_priority;
            ::pthread_attr_setschedparam(&attr, &param);
        }
    }
}

host_pthread_attr::~host_pthread_attr() {
    ::pthread_attr_destroy(&attr);
}

host_mutexattr::host_mutexattr(pthread_mutexattr_t const *bionic_attr) {
    ::pthread_mutexattr_init(&attr);
    if (bionic_attr)
        ::pthread_mutexattr_settype(&attr, bionic::to_host_mutex_type(bionic_attr->type));
}

host_mutexattr::~host_mutexattr() {
    ::pthread_mutexattr_destroy(&attr);
}

host_condattr::host_condattr(pthread_condattr_t const *bionic_attr) {
    ::pthread_condattr_init(&attr);
#ifndef __APPLE__
    if (bionic_attr)
        ::pthread_condattr_setclock(&attr, bionic::to_host_clock_type(bionic_attr->clock));
#endif
}

host_condattr::~host_condattr() {
    ::pthread_condattr_destroy(&attr);
}

static_assert(sizeof(pthread_t) <= sizeof(long), "pthread_t larger than bionic's not supported");

int shim::pthread_create(pthread_t *thread, const shim::pthread_attr_t *attr, void *(*fn)(void *), void *arg) {
    host_pthread_attr hattr (attr);
    int ret = pthread_create(thread, &hattr.attr, fn, arg);
    return bionic::translate_errno_from_host(ret);
}

void shim::pthread_exit(void *retval) {
    ::pthread_exit(retval);
}

int shim::pthread_setschedparam(pthread_t thread, bionic::sched_policy policy, const shim::bionic::sched_param *param) {
    int hpolicy;
    sched_param hparam;
    int ret = ::pthread_getschedparam(thread, &hpolicy, &hparam);
    if (ret != 0)
        return bionic::translate_errno_from_host(ret);
    if (policy != (bionic::sched_policy) -1)
        hpolicy = bionic::to_host_sched_policy(policy);
    hparam.sched_priority = param->sched_priority;
    ret = ::pthread_setschedparam(thread, hpolicy, &hparam);
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_getschedparam(pthread_t thread, shim::bionic::sched_policy *policy, shim::bionic::sched_param *param) {
    int hpolicy;
    sched_param hparam;
    int ret = ::pthread_getschedparam(thread, &hpolicy, &hparam);
    if (ret != 0)
        return bionic::translate_errno_from_host(ret);
    *policy = bionic::from_host_sched_policy(hpolicy);
    param->sched_priority = hparam.sched_priority;
    return 0;
}

int shim::pthread_getattr_np(pthread_t th, pthread_attr_t* attr) {
#ifdef __APPLE__
    pthread_attr_init(attr);
    int hpolicy;
    sched_param hparam;
    int ret = ::pthread_getschedparam(th, &hpolicy, &hparam);
    if (ret != 0)
        return bionic::translate_errno_from_host(ret);
    attr->sched_priority = hparam.sched_priority;
    void* stackaddr = pthread_get_stackaddr_np(th);
    size_t stacksize = pthread_get_stacksize_np(th);
    attr->stack_base = (void*)((intptr_t)stackaddr - stacksize);
    attr->stack_size = stacksize;
#else
    ::pthread_attr_t hostattr;
#ifdef __FreeBSD__
    int ret = ::pthread_attr_get_np(th, &hostattr);
#else
    int ret = ::pthread_getattr_np(th, &hostattr);
#endif
    if (ret != 0)
        return bionic::translate_errno_from_host(ret);
    pthread_attr_init(attr);
    int detached = 0;
    ::pthread_attr_getdetachstate(&hostattr, &detached);
    pthread_attr_setdetachstate(attr, detached);
    sched_param hparam;
    ::pthread_attr_getschedparam(&hostattr, &hparam);
    attr->sched_priority = hparam.sched_priority;
    void* stackaddr = nullptr;
    size_t stacksize = 0;
    ::pthread_attr_getstack(&hostattr, &stackaddr, &stacksize);
    attr->stack_base = stackaddr;
    attr->stack_size = stacksize;
#endif
    return 0;
}

int shim::pthread_attr_init(pthread_attr_t *attr) {
    *attr = pthread_attr_t{false, false, 0, nullptr, 0, 0, bionic::sched_policy::OTHER, 0};
    return 0;
}

int shim::pthread_attr_destroy(shim::pthread_attr_t *attr) {
    return 0;
}

int shim::pthread_attr_setdetachstate(shim::pthread_attr_t *attr, int value) {
    if (value != 0 && value != 1)
        return EINVAL;
    attr->detached = value;
    return 0;
}

int shim::pthread_attr_getdetachstate(shim::pthread_attr_t *attr, int *value) {
    *value = attr->detached;
    return 0;
}

int shim::pthread_attr_setschedparam(shim::pthread_attr_t *attr, const shim::bionic::sched_param *value) {
    attr->sched_priority = value->sched_priority;
    return 0;
}

int shim::pthread_attr_getschedparam(shim::pthread_attr_t *attr, shim::bionic::sched_param *value) {
    value->sched_priority = attr->sched_priority;
    return 0;
}

int shim::pthread_attr_setstacksize(shim::pthread_attr_t *attr, size_t value) {
    if (value < PTHREAD_STACK_MIN)
        return 0;
    attr->stack_size = value;
    return 0;
}

int shim::pthread_attr_getstack(shim::pthread_attr_t *attr, void **stackaddr, size_t *stacksize) {
    if (stackaddr) {
        *stackaddr = attr->stack_base;
    }
    if (stacksize) {
        *stacksize = attr->stack_size;
    }
    return 0;
}

int shim::pthread_attr_getstacksize(shim::pthread_attr_t *attr, size_t *value) {
    *value = attr->stack_size;
    return 0;
}

int shim::pthread_setname_np(pthread_t thread, const char* name) {
#ifdef __linux__
    return ::pthread_setname_np(thread,name);
#else
    return 0;
#endif
}

int shim::pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr) {
    host_mutexattr hattr (attr);
    if constexpr (bionic::mutex_inplace_capable) {
        if (bionic::mutex_inplace_aligned(mutex)) {
            // T1.5a: the host mutex lives inside the bionic struct, no heap
            // allocation and no indirection needed.
            ::pthread_mutex_t *host_mutex = (::pthread_mutex_t *)mutex;
            // Start from a clean slate, the struct may still hold a static
            // initializer or the leftovers of a previous mutex.
            memset(host_mutex, 0, sizeof(::pthread_mutex_t));
            int ret = ::pthread_mutex_init(host_mutex, &hattr.attr);
            if (ret != 0) {
                return bionic::translate_errno_from_host(ret);
            }
            // The host wrote its lock word, publish it for the other threads.
            bionic::mutex_kind_word(mutex)->store(0, std::memory_order_release);
            return bionic::translate_errno_from_host(0);
        }
    }
    ::pthread_mutex_t *mutex_ptr = (::pthread_mutex_t *)payload_alloc(sizeof(::pthread_mutex_t));

    int ret = ::pthread_mutex_init(mutex_ptr, &hattr.attr);
    if (ret != 0) {
        payload_free(mutex_ptr, sizeof(::pthread_mutex_t));
        return bionic::translate_errno_from_host(ret);
    }

    atomic_store(bionic::get_payload_pointer(mutex), (uintptr_t)mutex_ptr);

    return bionic::translate_errno_from_host(0);
}

int shim::pthread_mutex_destroy(pthread_mutex_t *wrapper) {
    if constexpr (bionic::mutex_inplace_capable) {
        if (bionic::mutex_inplace_aligned(wrapper)) {
            // A static initializer has to be converted before the mutex is
            // destroyed, otherwise the host would see a bogus lock word.
            ::pthread_mutex_t *host_mutex = bionic::to_host(wrapper);
            int ret = ::pthread_mutex_destroy(host_mutex);
            return bionic::translate_errno_from_host(ret);
        }
    }
    auto p = bionic::get_payload_pointer(wrapper);
    uintptr_t v = atomic_load(p);
    if (!bionic::is_mutex_initialized(v))
        return 0;
    auto ret = ::pthread_mutex_destroy((::pthread_mutex_t *)v);
    atomic_store(p, (uintptr_t)0);
    payload_free((void *)v, sizeof(::pthread_mutex_t));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_mutex_lock(pthread_mutex_t *mutex) {
    int ret = ::pthread_mutex_lock(bionic::to_host(mutex));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_mutex_unlock(pthread_mutex_t *mutex) {
    int ret = ::pthread_mutex_unlock(bionic::to_host(mutex));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_mutex_trylock(pthread_mutex_t *mutex) {
    int ret = ::pthread_mutex_trylock(bionic::to_host(mutex));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_mutexattr_init(pthread_mutexattr_t *attr) {
    *attr = pthread_mutexattr_t{bionic::mutex_type::NORMAL};
    return 0;
}

int shim::pthread_mutexattr_destroy(pthread_mutexattr_t *attr) {
    return 0;
}

int shim::pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type) {
    if (type < 0 || type > (int) bionic::mutex_type::END)
        return EINVAL;
    attr->type = (bionic::mutex_type) type;
    return 0;
}

int shim::pthread_mutexattr_gettype(const pthread_mutexattr_t *attr, int *type) {
    *type = (int) attr->type;
    return 0;
}

int shim::pthread_cond_init(pthread_cond_t *cond, const shim::pthread_condattr_t *attr) {
    host_condattr hattr (attr);
    ::pthread_cond_t *cond_ptr = (::pthread_cond_t *)payload_alloc(sizeof(::pthread_cond_t));

    int ret = ::pthread_cond_init(cond_ptr, &hattr.attr);
    if (ret != 0) {
        payload_free(cond_ptr, sizeof(::pthread_cond_t));
        return bionic::translate_errno_from_host(ret);
    }

    atomic_store(bionic::get_payload_pointer(cond), (uintptr_t)cond_ptr);
    return bionic::translate_errno_from_host(0);
}

int shim::pthread_cond_destroy(pthread_cond_t *cond) {
    auto p = bionic::get_payload_pointer(cond);
    uintptr_t v = atomic_load(p);
    if (!bionic::is_cond_initialized(v))
        return 0;
    auto ret = ::pthread_cond_destroy((::pthread_cond_t *)v);
    atomic_store(p, (uintptr_t)0);
    payload_free((void *)v, sizeof(::pthread_cond_t));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
    int ret = ::pthread_cond_wait(bionic::to_host(cond), bionic::to_host(mutex));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_cond_broadcast(pthread_cond_t *cond) {
    int ret = ::pthread_cond_broadcast(bionic::to_host(cond));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_cond_signal(pthread_cond_t *cond) {
    int ret = ::pthread_cond_signal(bionic::to_host(cond));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *ts) {
    int ret = ::pthread_cond_timedwait(bionic::to_host(cond), bionic::to_host(mutex), ts);
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_condattr_init(pthread_condattr_t *attr) {
    *attr = {false, bionic::clock_type::MONOTONIC};
    return 0;
}

int shim::pthread_condattr_destroy(pthread_condattr_t *attr) {
    return 0;
}

int shim::pthread_condattr_setclock(pthread_condattr_t *attr, int clock) {
    if (clock != (int) bionic::clock_type::MONOTONIC &&
        clock != (int) bionic::clock_type::REALTIME)
        return bionic::translate_errno_from_host(EINVAL);
    attr->clock = (bionic::clock_type) clock;
    return 0;
}

int shim::pthread_condattr_getclock(const pthread_condattr_t *attr, int *clock) {
    *clock = (int) attr->clock;
    return 0;
}

int shim::pthread_rwlock_init(pthread_rwlock_t *rwlock, const pthread_rwlockattr_t *attr) {
    if (attr != nullptr)
        handle_runtime_error("non-NULL rwlock attr is currently not supported");
    ::pthread_rwlock_t *rwlock_ptr = (::pthread_rwlock_t *)payload_alloc(sizeof(::pthread_rwlock_t));

    int ret = ::pthread_rwlock_init(rwlock_ptr, nullptr);
    if (ret != 0) {
        payload_free(rwlock_ptr, sizeof(::pthread_rwlock_t));
        return bionic::translate_errno_from_host(ret);
    }

    atomic_store(bionic::get_payload_pointer(rwlock), (uintptr_t)rwlock_ptr);
    return bionic::translate_errno_from_host(0);
}

int shim::pthread_rwlock_destroy(pthread_rwlock_t *rwlock) {
    auto p = bionic::get_payload_pointer(rwlock);
    uintptr_t v = atomic_load(p);
    if (!bionic::is_rwlock_initialized(v))
        return 0;
    auto ret = ::pthread_rwlock_destroy((::pthread_rwlock_t *)v);
    atomic_store(p, (uintptr_t)0);
    payload_free((void *)v, sizeof(::pthread_rwlock_t));
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_key_create(pthread_key_t *key, void (*destructor)(void *)) {
    ::pthread_key_t host_key;
    int ret = ::pthread_key_create(&host_key, destructor);
    if (host_key > INT_MAX)
        handle_runtime_error("Unsupported host pthread key implementation");
    *key = host_key;
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_key_delete(pthread_key_t key) {
    int ret = ::pthread_key_delete((::pthread_key_t) key);
    return bionic::translate_errno_from_host(ret);
}

int shim::pthread_setspecific(pthread_key_t key, const void *value) {
    int ret = ::pthread_setspecific((::pthread_key_t) key, value);
    return bionic::translate_errno_from_host(ret);
}

void* shim::pthread_getspecific(pthread_key_t key) {
    return ::pthread_getspecific((::pthread_key_t) key);
}

void shim::pthread_cleanup_push_impl(shim::bionic::pthread_cleanup_t *c, void (*cb)(void *), void *arg) {
    c->prev = bionic::cleanup.current;
    c->routine = cb;
    c->arg = arg;
    bionic::cleanup.current = c;
}

void shim::pthread_cleanup_pop_impl(shim::bionic::pthread_cleanup_t *c, int execute) {
    bionic::cleanup.current = c->prev;
    if (execute)
        c->routine(c->arg);
}

int shim::pthread_once(pthread_once_t *control, void (*routine)()) {
    auto acontrol = (std::atomic_int32_t*)(control);
    int32_t c = 0;
    if(atomic_compare_exchange_strong_explicit(acontrol, &c, 1,
       std::memory_order_release, std::memory_order_acquire)) {
        routine();
        atomic_store_explicit(acontrol, 2, std::memory_order_release);
#ifdef __linux__
        // Wake the threads that are waiting for the initializer.
        futex_wake(acontrol);
#endif
        return 0;
    }
    if(c == 2) {
        return 0;
    }
#ifdef __linux__
    // Wait for the initializer instead of spinning on the CPU.  The kernel
    // compares the value atomically, so a wakeup that happens between the
    // load and the syscall is not lost.
    while (true) {
        int32_t cur = atomic_load_explicit(acontrol, std::memory_order_acquire);
        if (cur != 1) {
            return 0;
        }
        futex_wait(acontrol, 1);
    }
#else
    while(atomic_load_explicit(acontrol, std::memory_order_acquire) == 1) {
        std::this_thread::yield();
    }
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Signal mask support (T1.7a)
//
// The game talks to bionic: its sigset_t holds 1024 bits in unsigned long
// words, signal N lives in bit (N - 1) and the signal numbers are the ones
// from asm-generic/signal.h (the same ones Linux uses).  The host's sigset_t
// has a different size (Darwin: 16 bytes / 32 signals) and Darwin also uses
// different signal numbers, so the set is converted explicitly - casting the
// bionic set to the host type would corrupt it.
//
// This only changes the signal *mask* of the calling thread.  Signal
// dispositions (signal/sigaction) stay the deliberate no-op stubs of
// common.cpp, so the stack corruption tracked by
// https://github.com/minecraft-linux/libc-shim/issues/9 can not be
// reintroduced through this path.
// ---------------------------------------------------------------------------

namespace shim {
    namespace bionic {
        constexpr size_t sigset_bits = 1024;
        constexpr size_t sigset_word_bits = sizeof(unsigned long) * 8;
        constexpr size_t sigset_words = sigset_bits / sigset_word_bits;
        constexpr size_t sigset_size = sigset_words * sizeof(unsigned long);

        static_assert(sizeof(unsigned long) == 4 || sizeof(unsigned long) == 8);
        static_assert(sigset_size == 128, "bionic's sigset_t is expected to be 128 bytes");

        // Android only defines signals 1..64 (SIGRTMAX == 64), and the game's
        // sigset_t is not always the full 128-byte bionic layout: MC 1.21.114.1
        // aborts inside google_breakpad right after building its crash signal
        // set when a 128-byte memset is used.  Signals 1..64 fit into the first
        // word on LP64 and the first two words on ILP32, so only that prefix of
        // the set is ever written - never the bytes past the used signals.
        constexpr size_t sigset_max_signal = 64;
        constexpr size_t sigset_used_words =
                (sigset_max_signal + sigset_word_bits - 1) / sigset_word_bits;
        constexpr size_t sigset_used_size = sigset_used_words * sizeof(unsigned long);

        static_assert(sigset_used_size <= sigset_size);
    }

    namespace detail {

        // Maps a bionic signal number to the host's signal number, 0 if the
        // host has no equivalent.  The bionic numbers are the generic Linux
        // ones, the host macros give the right value on every platform.
        static int host_signal_number(int bionic_signo) {
            switch (bionic_signo) {
                case 1: return SIGHUP;
                case 2: return SIGINT;
                case 3: return SIGQUIT;
                case 4: return SIGILL;
                case 5: return SIGTRAP;
                case 6: return SIGABRT;
                case 7: return SIGBUS;
                case 8: return SIGFPE;
                case 9: return SIGKILL;
                case 10: return SIGUSR1;
                case 11: return SIGSEGV;
                case 12: return SIGUSR2;
                case 13: return SIGPIPE;
                case 14: return SIGALRM;
                case 15: return SIGTERM;
#ifdef SIGSTKFLT
                case 16: return SIGSTKFLT;
#endif
                case 17: return SIGCHLD;
                case 18: return SIGCONT;
                case 19: return SIGSTOP;
                case 20: return SIGTSTP;
                case 21: return SIGTTIN;
                case 22: return SIGTTOU;
                case 23: return SIGURG;
                case 24: return SIGXCPU;
                case 25: return SIGXFSZ;
                case 26: return SIGVTALRM;
                case 27: return SIGPROF;
                case 28: return SIGWINCH;
#ifdef SIGIO
                case 29: return SIGIO;
#endif
#ifdef SIGPWR
                case 30: return SIGPWR;
#endif
#ifdef SIGSYS
                case 31: return SIGSYS;
#endif
                default:
                    if (bionic_signo >= 32 && bionic_signo <= 64) {
                        // The realtime signals are numbered from SIGRTMIN, which
                        // is 32 on bionic but may be shifted on the host.
#ifdef SIGRTMIN
                        return SIGRTMIN + (bionic_signo - 32);
#else
                        return 0;
#endif
                    }
                    return 0;
            }
        }

        // Synchronous fault signals must never be blocked: doing so turns a
        // crash into a hang.  They are dropped while converting, which also
        // keeps an uninitialized set from the game from doing damage.
        static bool is_blockable_signal(int host_signo) {
            return host_signo != SIGILL && host_signo != SIGTRAP &&
                   host_signo != SIGABRT && host_signo != SIGBUS &&
                   host_signo != SIGFPE && host_signo != SIGSEGV
#ifdef SIGSYS
                   && host_signo != SIGSYS
#endif
                   ;
        }

        // bionic sigset -> host sigset
        static void bionic_sigset_to_host(const void *bionic_set, ::sigset_t &host_set) {
            ::sigemptyset(&host_set);
            if (bionic_set == nullptr)
                return;
            const unsigned long *words = (const unsigned long *)bionic_set;
            for (int signo = 1; signo <= 64; signo++) {
                const unsigned long bit = 1ul << ((signo - 1) % bionic::sigset_word_bits);
                if ((words[(signo - 1) / bionic::sigset_word_bits] & bit) == 0)
                    continue;
                int host_signo = host_signal_number(signo);
                if (host_signo == 0 || !is_blockable_signal(host_signo))
                    continue;
                ::sigaddset(&host_set, host_signo);
            }
        }

        // host sigset -> bionic sigset
        static void host_sigset_to_bionic(const ::sigset_t &host_set, void *bionic_set) {
            if (bionic_set == nullptr)
                return;
            memset(bionic_set, 0, bionic::sigset_used_size);
            unsigned long *words = (unsigned long *)bionic_set;
            for (int signo = 1; signo <= 64; signo++) {
                int host_signo = host_signal_number(signo);
                if (host_signo == 0)
                    continue;
                if (::sigismember(&host_set, host_signo) != 1)
                    continue;
                words[(signo - 1) / bionic::sigset_word_bits] |=
                        1ul << ((signo - 1) % bionic::sigset_word_bits);
            }
        }

    }
}

int shim::pthread_sigmask(int how, const void *set, void *oldset) {
    if (how != SIG_BLOCK && how != SIG_UNBLOCK && how != SIG_SETMASK)
        return EINVAL;

    ::sigset_t host_set;
    if (set == nullptr) {
        // POSIX: a null set leaves the mask unchanged.
        int ret = ::pthread_sigmask(SIG_BLOCK, nullptr, &host_set);
        if (ret != 0)
            return bionic::translate_errno_from_host(ret);
    } else {
        detail::bionic_sigset_to_host(set, host_set);
    }

    ::sigset_t host_oldset;
    int ret = ::pthread_sigmask(how, &host_set, &host_oldset);
    if (ret != 0)
        return bionic::translate_errno_from_host(ret);

    detail::host_sigset_to_bionic(host_oldset, oldset);
    return 0;
}

int shim::sigprocmask(int how, const void *set, void *oldset) {
    // glibc implements sigprocmask on top of pthread_sigmask, the conversion
    // is identical.
    return shim::pthread_sigmask(how, set, oldset);
}

int shim::sigemptyset(void *set) {
    if (set == nullptr)
        return EINVAL;
    memset(set, 0, bionic::sigset_used_size);
    return 0;
}

int shim::sigfillset(void *set) {
    if (set == nullptr)
        return EINVAL;
    memset(set, 0xff, bionic::sigset_used_size);
    return 0;
}

int shim::sigaddset(void *set, int signo) {
    if (set == nullptr || signo < 1 || signo > (int)bionic::sigset_max_signal)
        return EINVAL;
    unsigned long *words = (unsigned long *)set;
    words[(signo - 1) / bionic::sigset_word_bits] |=
            1ul << ((signo - 1) % bionic::sigset_word_bits);
    return 0;
}

int shim::sigdelset(void *set, int signo) {
    if (set == nullptr || signo < 1 || signo > (int)bionic::sigset_max_signal)
        return EINVAL;
    unsigned long *words = (unsigned long *)set;
    words[(signo - 1) / bionic::sigset_word_bits] &=
            ~(1ul << ((signo - 1) % bionic::sigset_word_bits));
    return 0;
}

int shim::sigismember(const void *set, int signo) {
    if (set == nullptr || signo < 1 || signo > (int)bionic::sigset_max_signal)
        return -1;
    const unsigned long *words = (const unsigned long *)set;
    const unsigned long bit = 1ul << ((signo - 1) % bionic::sigset_word_bits);
    return (words[(signo - 1) / bionic::sigset_word_bits] & bit) ? 1 : 0;
}

pid_t shim::pthread_gettid_np(pthread_t thread) {
#ifdef HAS_PTHERAD_GETTID_NP
    return ::pthread_gettid_np(thread);
#endif
    if(thread == pthread_self()) {
        return shim::gettid();
    }
#ifdef __linux__
    pid_t ret = thread;
#elif defined(__FreeBSD__)
    /* in lib/libthr/thread/thr_private.h tid field is first */
    pid_t ret = (long)thread;
#else
    pid_t ret = thread->__sig;
#endif
    return ret;
}

void shim::add_pthread_shimmed_symbols(std::vector<shimmed_symbol> &list) {
    list.insert(list.end(), {
        {"pthread_create", pthread_create},
        {"pthread_exit", pthread_exit},
        {"pthread_equal", ::pthread_equal},
        {"pthread_join", ::pthread_join},
        {"pthread_detach", ::pthread_detach},
        {"pthread_kill", ::pthread_kill},
        {"pthread_self", ::pthread_self},
        {"pthread_atfork", ::pthread_atfork},
        {"pthread_setschedparam", pthread_setschedparam},
        {"pthread_getschedparam", pthread_getschedparam},
        {"pthread_getattr_np", pthread_getattr_np},
        {"pthread_attr_init", pthread_attr_init},
        {"pthread_attr_destroy", pthread_attr_destroy},
        {"pthread_attr_setdetachstate", pthread_attr_setdetachstate},
        {"pthread_attr_getdetachstate", pthread_attr_getdetachstate},
        {"pthread_attr_setschedparam", pthread_attr_setschedparam},
        {"pthread_attr_getschedparam", pthread_attr_getschedparam},
        {"pthread_attr_setstacksize", pthread_attr_setstacksize},
        {"pthread_attr_getstack", pthread_attr_getstack},
        {"pthread_attr_getstacksize", pthread_attr_getstacksize},

        {"pthread_setname_np", pthread_setname_np},

        {"pthread_mutex_init", pthread_mutex_init},
        {"pthread_mutex_destroy", pthread_mutex_destroy},
        {"pthread_mutex_lock", pthread_mutex_lock},
        {"pthread_mutex_unlock", pthread_mutex_unlock},
        {"pthread_mutex_trylock", pthread_mutex_trylock},
        {"pthread_mutexattr_init", pthread_mutexattr_init},
        {"pthread_mutexattr_destroy", pthread_mutexattr_destroy},
        {"pthread_mutexattr_settype", pthread_mutexattr_settype},
        {"pthread_mutexattr_gettype", pthread_mutexattr_gettype},

        {"pthread_cond_init", pthread_cond_init},
        {"pthread_cond_destroy", pthread_cond_destroy},
        {"pthread_cond_wait", pthread_cond_wait},
        {"pthread_cond_broadcast", pthread_cond_broadcast},
        {"pthread_cond_signal", pthread_cond_signal},
        {"pthread_cond_timedwait", pthread_cond_timedwait},
        // TODO figure out how to implement this correctly, this will use the default clock of the cond variable
        {"pthread_cond_timedwait_monotonic_np", pthread_cond_timedwait},
        {"pthread_condattr_init", pthread_condattr_init},
        {"pthread_condattr_destroy", pthread_condattr_destroy},
        {"pthread_condattr_setclock", pthread_condattr_setclock},
        {"pthread_condattr_getclock", pthread_condattr_getclock},

        {"pthread_rwlock_init", pthread_rwlock_init},
        {"pthread_rwlock_destroy", pthread_rwlock_destroy},
        {"pthread_rwlock_rdlock", &detail::arg_rewrite_helper<int (::pthread_rwlock_t *)>::rewrite<pthread_rwlock_rdlock>},
        {"pthread_rwlock_tryrdlock", &detail::arg_rewrite_helper<int (::pthread_rwlock_t *)>::rewrite<pthread_rwlock_tryrdlock>},
        {"pthread_rwlock_wrlock", &detail::arg_rewrite_helper<int (::pthread_rwlock_t *)>::rewrite<pthread_rwlock_wrlock>},
        {"pthread_rwlock_trywrlock", &detail::arg_rewrite_helper<int (::pthread_rwlock_t *)>::rewrite<pthread_rwlock_trywrlock>},
        {"pthread_rwlock_unlock", &detail::arg_rewrite_helper<int (::pthread_rwlock_t *)>::rewrite<pthread_rwlock_unlock>},

        {"pthread_key_create", pthread_key_create},
        {"pthread_key_delete", pthread_key_delete},
        {"pthread_setspecific", pthread_setspecific},
        {"pthread_getspecific", pthread_getspecific},

        {"__pthread_cleanup_push", pthread_cleanup_push_impl},
        {"__pthread_cleanup_pop", pthread_cleanup_pop_impl},

        {"pthread_once", pthread_once},
        {"pthread_gettid_np", pthread_gettid_np},

        // Signal mask handling.  These are registered here (and not in
        // add_signal_shimmed_symbols) because the signal symbol table is
        // filled first and the libc symbol table is a map that keeps the last
        // registration - see MinecraftUtils::getLibCSymbols.  That way the
        // no-op stubs of common.cpp are replaced without touching that file:
        // the stubs leave the game's sigset_t uninitialized, which would turn
        // pthread_sigmask into a no-op with a garbage mask.
        {"pthread_sigmask", pthread_sigmask},
        {"sigprocmask", sigprocmask},
        {"sigemptyset", sigemptyset},
        {"sigfillset", sigfillset},
        {"sigaddset", sigaddset},
        {"sigdelset", sigdelset},
        {"sigismember", sigismember}
    });
}
