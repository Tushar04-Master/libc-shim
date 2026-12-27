#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <libc_shim.h>
#include "meta.h"
#include "argrewrite.h"
#include "common.h"

// The macOS SDK declares the sigset helpers as function-like macros that
// operate on the host sigset_t, while this file implements them as shims over
// the bionic representation (T1.7a). On Linux/glibc they are plain functions.
// Drop the macros here so the declarations below parse and the real libSystem
// functions can be called for the host-side set conversion.
#ifdef __APPLE__
#undef sigemptyset
#undef sigfillset
#undef sigaddset
#undef sigdelset
#undef sigismember
#endif

namespace shim {

    namespace bionic {
        using atomic_uintptr_t = std::atomic_uintptr_t;

        static_assert(alignof(atomic_uintptr_t) == alignof(uintptr_t));
        static_assert(sizeof(atomic_uintptr_t) == sizeof(uintptr_t));

        struct pthread_mutex_t {
#if defined(__LP64__)
            int32_t data[10];
#else
            int32_t data[1];
#endif
        };

        static_assert(alignof(pthread_mutex_t) == 4);
#if defined(__LP64__)
        static_assert(sizeof(pthread_mutex_t) == 40, "unexpected size of the bionic pthread_mutex_t");
#endif

        constexpr size_t mutex_init_value = 0;
        constexpr size_t recursive_mutex_init_value = 0x4000;
        constexpr size_t errorcheck_mutex_init_value = 0x8000;

        // T1.5a: store the host mutex directly inside the bionic struct.
        //
        // Linux' host mutex is 40 bytes on LP64, exactly the size of bionic's
        // pthread_mutex_t, so it fits into the struct and does not need a
        // heap allocated payload with a pointer indirection on every
        // lock/unlock.  The host mutex has a stricter alignment (8) than the
        // bionic struct (4), so only mutexes that happen to be aligned
        // suitably are stored in place - the others keep using the payload.
#if defined(__linux__) && defined(__LP64__)
        static_assert(sizeof(::pthread_mutex_t) <= sizeof(pthread_mutex_t),
                "the host pthread_mutex_t does not fit into the bionic struct");
        constexpr bool mutex_inplace_capable = sizeof(::pthread_mutex_t) <= sizeof(pthread_mutex_t);
#else
        constexpr bool mutex_inplace_capable = false;
#endif

        // bionic encodes the kind of a statically initialized mutex in the
        // upper bits of the first word of the struct:
        //   0x0000 - normal, 0x4000 - recursive, 0x8000 - errorcheck
        // The host uses that very same word as the futex lock word of the
        // mutex (0 - unlocked, 1 - locked, 2 - locked and contended), so the
        // kind bits are never set by the host and can be used to detect a
        // static initializer that still has to be converted.
        constexpr int32_t mutex_kind_mask = 0xC000;
        constexpr int32_t mutex_recursive_kind = 0x4000;
        constexpr int32_t mutex_errorcheck_kind = 0x8000;
        // Marker for "another thread is converting this mutex right now".
        constexpr int32_t mutex_converting_kind = 0xC000;

        inline std::atomic<int32_t> *mutex_kind_word(pthread_mutex_t *mutex) {
            return reinterpret_cast<std::atomic<int32_t> *>(&mutex->data[0]);
        }

        inline bool mutex_inplace_aligned(pthread_mutex_t const *mutex) {
            return ((uintptr_t)mutex % alignof(::pthread_mutex_t)) == 0;
        }

        template<class T> atomic_uintptr_t *get_payload_pointer(T *p) {
#if defined(__LP64__)
            uintptr_t v = (uintptr_t)p;
            // leave the first 4 bytes untouched (for init value)
            static constexpr size_t header_size = sizeof(int32_t);
            static constexpr size_t pointer_alignment = alignof(atomic_uintptr_t);
            static constexpr size_t max_header_size = header_size + pointer_alignment - 1;
            v += max_header_size;
            v &= -pointer_alignment;
            static_assert(max_header_size + sizeof(atomic_uintptr_t) < sizeof(*p), "Not enough space for payload pointer");
            p = (T *)v;
#else
            static_assert(alignof(atomic_uintptr_t) == alignof(T));
            static_assert(sizeof(atomic_uintptr_t) == sizeof(T));
#endif
            return (atomic_uintptr_t *)p;
        }


        inline bool is_mutex_initialized(uintptr_t v) {
#if defined(__LP64__)
            return v != 0;
#else
            constexpr uintptr_t INIT_MUTEX_MASK = ~(3u << 14);
            return (v & INIT_MUTEX_MASK) != 0;
#endif
        }

        ::pthread_mutex_t * mutex_static_initializer(int32_t init_value, bionic::atomic_uintptr_t *p, uintptr_t payload);
        // T1.5a: converts a bionic static initializer (the mutex kind is
        // encoded in the first word) into a host mutex stored in place.
        ::pthread_mutex_t * mutex_convert_static_initializer(pthread_mutex_t *mutex, int32_t kind);

        struct pthread_cond_t {
#if defined(__LP64__)
            int32_t data[12];
#else
            int32_t data[1];
#endif
        };

        inline bool is_cond_initialized(uintptr_t v) {
            return v != 0;
        }

        ::pthread_cond_t * cond_static_initializer(bionic::atomic_uintptr_t *p, uintptr_t payload);

        struct pthread_rwlock_t {
#if defined(__LP64__)
            int32_t data[14];
#else
            int32_t data[1];
#endif
        };

        inline bool is_rwlock_initialized(uintptr_t v) {
            return v != 0;
        }

        ::pthread_rwlock_t * rwlock_static_initializer(bionic::atomic_uintptr_t *p, uintptr_t payload);
        template <>
        inline auto to_host<pthread_mutex_t>(pthread_mutex_t const *o) {
            if constexpr (mutex_inplace_capable) {
                if (mutex_inplace_aligned(o)) {
                    // The host mutex lives inside the bionic struct, the first
                    // word tells whether it still carries bionic's static
                    // initializer encoding.
                    auto *kind_word = mutex_kind_word(const_cast<pthread_mutex_t *>(o));
                    int32_t kind = kind_word->load(std::memory_order_acquire);
                    if ((kind & mutex_kind_mask) == 0) [[likely]] {
                        // Either an already initialized host mutex or bionic's
                        // PTHREAD_MUTEX_INITIALIZER - an all zero struct, which
                        // is a valid normal host mutex as well.
                        return (::pthread_mutex_t *)o;
                    }
                    return mutex_convert_static_initializer(const_cast<pthread_mutex_t *>(o), kind);
                }
            }
            atomic_uintptr_t *payload_ptr = get_payload_pointer(const_cast<pthread_mutex_t *>(o));
            uintptr_t payload = atomic_load_explicit(payload_ptr, std::memory_order_relaxed);
            if(is_mutex_initialized(payload)) [[likely]] {
                return (::pthread_mutex_t *)payload;
            }
            return mutex_static_initializer(o->data[0], payload_ptr, payload);
        }
        template <>
        inline auto to_host<pthread_cond_t>(pthread_cond_t const *o) {
            atomic_uintptr_t *payload_ptr = get_payload_pointer(const_cast<pthread_cond_t *>(o));
            uintptr_t payload = atomic_load_explicit(payload_ptr, std::memory_order_relaxed);
            if(is_cond_initialized(payload)) [[likely]] {
                return (::pthread_cond_t *)payload;
            }
            return cond_static_initializer(payload_ptr, payload);
        }
        template <>
        inline auto to_host<pthread_rwlock_t>(pthread_rwlock_t const *o) {
            atomic_uintptr_t *payload_ptr = get_payload_pointer(const_cast<pthread_rwlock_t *>(o));
            uintptr_t payload = atomic_load_explicit(payload_ptr, std::memory_order_relaxed);
            if(is_rwlock_initialized(payload)) [[likely]] {
                return (::pthread_rwlock_t *)payload;
            }
            return rwlock_static_initializer(payload_ptr, payload);
        }

        enum class mutex_type : uint32_t {
            NORMAL = 0,
            RECURSIVE = 1,
            ERRORCHECK = 2,
            END = 2
        };

        static int to_host_mutex_type(mutex_type type);

        struct pthread_mutexattr_t {
            mutex_type type : 4;
        };

        struct pthread_condattr_t {
            bool shared : 1;
            clock_type clock : 2;
        };

        enum class sched_policy {
            OTHER = 0,
            FIFO = 1
        };

        static int to_host_sched_policy(sched_policy type);
        static sched_policy from_host_sched_policy(int type);

        struct pthread_attr_t {
            bool detached : 1;
            bool user_stack : 1;
            uint32_t filler : 32-2;
            void* stack_base;
            size_t stack_size;
            size_t guard_size;
            sched_policy sched_policy;
            int sched_priority;
#if defined(__LP64__)
            int64_t priv[2];
#endif
        };

        struct sched_param {
            int sched_priority;
        };

        struct pthread_cleanup_t {
            pthread_cleanup_t *prev;
            void (*routine)(void *);
            void *arg;
        };

        using pthread_key_t = uint32_t;
        using pthread_once_t = int;

        struct pthread_cleanup_holder {
            pthread_cleanup_t *current = nullptr;

            ~pthread_cleanup_holder();
        };

        extern thread_local pthread_cleanup_holder cleanup;

        // T1.5b: statistics of the macOS sync payload slab pool (mutex/cond
        // and rwlock classes). Zero on every other platform, where the
        // payloads are plain malloc/free. Used by bench/tests only.
        struct slab_pool_stats {
            size_t chunks;       // 64 KiB chunks malloc'd so far
            size_t outstanding;  // slots handed out and not returned yet
        };
        slab_pool_stats mutex_pool_stats();
        slab_pool_stats rwlock_pool_stats();

    }

    using pthread_attr_t = bionic::pthread_attr_t;

    using pthread_mutex_t = bionic::pthread_mutex_t;
    using pthread_mutexattr_t = bionic::pthread_mutexattr_t;

    using pthread_cond_t = bionic::pthread_cond_t;
    using pthread_condattr_t = bionic::pthread_condattr_t;

    using pthread_rwlock_t = bionic::pthread_rwlock_t;

    using pthread_key_t = bionic::pthread_key_t;
    using pthread_once_t = bionic::pthread_once_t;

    struct host_pthread_attr {

        ::pthread_attr_t attr;

        host_pthread_attr(bionic::pthread_attr_t const *bionic_attr);

        ~host_pthread_attr();

    };

    struct host_mutexattr {

        ::pthread_mutexattr_t attr;

        host_mutexattr(bionic::pthread_mutexattr_t const *bionic_attr);

        ~host_mutexattr();

    };

    struct host_condattr {

        ::pthread_condattr_t attr;

        host_condattr(bionic::pthread_condattr_t const *bionic_attr);

        ~host_condattr();

    };

    int pthread_create(pthread_t *thread, pthread_attr_t const *attr, void* (*fn)(void *), void *arg);
    void pthread_exit(void *retval);
    int pthread_setschedparam(pthread_t thread, bionic::sched_policy policy, const bionic::sched_param *param);
    int pthread_getschedparam(pthread_t thread, bionic::sched_policy *policy, bionic::sched_param *param);
    int pthread_getattr_np(pthread_t th, pthread_attr_t* attr);

    int pthread_attr_init(pthread_attr_t *attr);
    int pthread_attr_destroy(pthread_attr_t *attr);
    int pthread_attr_setdetachstate(pthread_attr_t *attr, int value);
    int pthread_attr_getdetachstate(pthread_attr_t *attr, int *value);
    int pthread_attr_setschedparam(pthread_attr_t *attr, const bionic::sched_param *value);
    int pthread_attr_getschedparam(pthread_attr_t *attr, bionic::sched_param *value);
    int pthread_attr_setstacksize(pthread_attr_t *attr, size_t value);
    int pthread_attr_getstack(pthread_attr_t *attr, void **stackaddr, size_t *stacksize);
    int pthread_attr_getstacksize(pthread_attr_t *attr, size_t *value);

    int pthread_setname_np(pthread_t thread, const char* name);

    int pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr);
    int pthread_mutex_destroy(pthread_mutex_t *mutex);
    int pthread_mutex_lock(pthread_mutex_t *mutex);
    int pthread_mutex_unlock(pthread_mutex_t *mutex);
    int pthread_mutex_trylock(pthread_mutex_t *mutex);

    int pthread_mutexattr_init(pthread_mutexattr_t *attr);
    int pthread_mutexattr_destroy(pthread_mutexattr_t *attr);
    int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type);
    int pthread_mutexattr_gettype(const pthread_mutexattr_t *attr, int *type);

    int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr);
    int pthread_cond_destroy(pthread_cond_t* cond);
    int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex);
    int pthread_cond_broadcast(pthread_cond_t *cond);
    int pthread_cond_signal(pthread_cond_t *cond);
    int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *ts);

    int pthread_condattr_init(pthread_condattr_t *attr);
    int pthread_condattr_destroy(pthread_condattr_t *attr);
    int pthread_condattr_setclock(pthread_condattr_t *attr, int clock);
    int pthread_condattr_getclock(const pthread_condattr_t *attr, int *clock);

    int pthread_rwlock_init(pthread_rwlock_t *rwlock, const pthread_rwlockattr_t *attr);
    int pthread_rwlock_destroy(pthread_rwlock_t* rwlock);

    int pthread_key_create(pthread_key_t *key, void (*destructor)(void*));
    int pthread_key_delete(pthread_key_t key);
    int pthread_setspecific(pthread_key_t key, const void *value);
    void *pthread_getspecific(pthread_key_t key);

    void pthread_cleanup_push_impl(bionic::pthread_cleanup_t *c, void (*cb)(void *), void *arg);
    void pthread_cleanup_pop_impl(bionic::pthread_cleanup_t *c, int execute);

    int pthread_once(pthread_once_t *control, void (*routine)());

    // Signal mask handling (T1.7a).
    //
    // The game uses bionic's sigset_t (1024 bits, signal N in bit N-1) while the
    // host uses a different representation, so the set is converted explicitly.
    // Only the mask of the calling thread is touched - signal dispositions stay
    // the no-op stubs of common.cpp (see libc-shim issue #9).
    int pthread_sigmask(int how, const void *set, void *oldset);
    int sigprocmask(int how, const void *set, void *oldset);
    int sigemptyset(void *set);
    int sigfillset(void *set);
    int sigaddset(void *set, int signo);
    int sigdelset(void *set, int signo);
    int sigismember(const void *set, int signo);

    pid_t pthread_gettid_np(pthread_t thread);

    void add_pthread_shimmed_symbols(std::vector<shimmed_symbol> &list);

    namespace detail {

        template <>
        struct arg_rewrite<::pthread_rwlock_t *> : bionic_ptr_rewriter<typename ::pthread_rwlock_t *, pthread_rwlock_t *> {};

    }

}
