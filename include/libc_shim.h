#pragma once

#include <vector>
#include <string>
#include <cstdint>

namespace shim {

    struct shimmed_symbol {
        const char *name;
        void *value;

        shimmed_symbol(const char *name, void *value)
            : name(name), value(value) {}

        template <typename Ret, typename ...Args>
        shimmed_symbol(const char *name, Ret (*ptr)(Args...))
            : name(name), value((void*) ptr) {}

        template <typename Ret, typename ...Args>
        shimmed_symbol(const char *name, Ret (*ptr)(Args..., ...))
                : name(name), value((void*) ptr) {}
    };

    std::vector<shimmed_symbol> get_shimmed_symbols();

    // Rewrite filesystem access
    extern std::vector<std::pair<std::string, std::string>> rewrite_filesystem_access;

    // T1.1b: indirection for the game's allocator symbols.
    //
    // The malloc-family entries of the shimmed symbol tables used to forward
    // straight to the host's ::malloc family. They now go through these
    // hooks, whose default is exactly the old behaviour (the host allocator).
    // When the launcher is built with USE_SNMALLOC it installs snmalloc's
    // entry points here at startup, so the *game's* C/C++ allocations are
    // served by snmalloc while host code - which calls ::malloc/::operator
    // new directly - keeps libsystem_malloc/glibc. That split is the whole
    // point: the T1.1a crash was a global operator new override handing
    // snmalloc pointers to host dylibs that freed them with the system
    // allocator. With the hooks, only code whose allocator imports resolve
    // through the shim tables (the game and its bundled libs) crosses over.
    //
    // set_allocator_hooks must be called once, before any game library is
    // loaded - it is not synchronised.
    struct allocator_hooks {
        void *(*malloc)(size_t);
        void (*free)(void *);
        void *(*calloc)(size_t, size_t);
        void *(*realloc)(void *, size_t);
        void *(*valloc)(size_t);
        void *(*memalign)(size_t, size_t);
        int (*posix_memalign)(void **, size_t, size_t);
        void *(*operator_new)(size_t);
        void (*operator_delete)(void *);
        size_t (*malloc_usable_size)(const void *);
    };

    extern allocator_hooks g_allocator_hooks;

    void set_allocator_hooks(allocator_hooks const &hooks);

    [[noreturn]] void handle_runtime_error(const char* fmt, ...);
}