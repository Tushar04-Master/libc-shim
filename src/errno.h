#pragma once

#include <cstddef>
#include <stdexcept>
#include <cstdio>
#include <cerrno>
#include <type_traits>

#ifdef __APPLE__
#define ERRNO_TRANSLATION
#endif

namespace shim {

    namespace bionic {

#ifdef ERRNO_TRANSLATION
        extern thread_local int errno_value;
#endif

        int translate_errno_from_host(int err);

        int translate_errno_to_host(int err);

        int *get_errno();

        void set_errno(int err);

#ifdef ERRNO_TRANSLATION
        void update_errno();
        void sync_errno();
#else
        inline void update_errno() {}
        inline void sync_errno() {}
#endif

    }

    char *strerror(int err);

    int strerror_r(int err, char* buf, size_t len);


    namespace detail {

        // CONTRACT (T1.4a follow-up): only register functions wrapped with
        // WithErrnoUpdate/errno_update_helper that are plain C functions which
        // cannot throw. The T1.4a hot-path rewrite removed the try/catch and
        // the RAII errno restoration on purpose - an exception escaping a
        // wrapped call would now propagate straight into Android code that
        // has no idea about C++ unwinding through its frames.
        template <typename T>
        struct errno_update_helper;
        template <typename Ret, typename ...Args>
        struct errno_update_helper<Ret (Args...)> {
            template <Ret (*Ptr)(Args...)>
            static Ret wrapper(Args... args) {
                // code like `errno = 0;`
                // needs reverse update to work, otherwise the errno reset doesn't work on macOS
                bionic::sync_errno();
                // The wrapped functions are plain C calls that cannot throw, so the
                // try/catch and the RAII destructor it used to run were pure overhead on
                // the read/write/close/lseek hot path. errno only changes when the host
                // call reports failure, so translate exactly then.
                if constexpr(std::is_void_v<Ret>) {
                    Ptr(args...);
                    bionic::update_errno();
                } else {
                    Ret ret = Ptr(args...);
                    if constexpr(std::is_pointer_v<Ret>) {
                        if (ret == nullptr) [[unlikely]]
                            bionic::update_errno();
                    } else if constexpr(std::is_integral_v<Ret> && !std::is_same_v<Ret, bool>) {
                        if (ret == (Ret)-1) [[unlikely]]
                            bionic::update_errno();
                    } else {
                        // strto*/strtod families report errors via errno only
                        bionic::update_errno();
                    }
                    return ret;
                }
            }
        };
        template <typename Ret, typename ...Args>
        struct errno_update_helper<Ret (Args...) noexcept> : errno_update_helper<Ret (Args...)> {
        };
        template <typename Ret, typename ...Args>
        struct errno_update_helper<Ret (&)(Args...)> : errno_update_helper<Ret (Args...)> {
        };
        template <typename Ret, typename ...Args>
        struct errno_update_helper<Ret (&)(Args...) noexcept> : errno_update_helper<Ret (Args...)> {
        };

    }

}

#ifdef ERRNO_TRANSLATION
#define WithErrnoUpdate(ptr) (&shim::detail::errno_update_helper<typeof(ptr)>::wrapper<ptr>)
#else
#define WithErrnoUpdate(ptr) ptr
#endif