#pragma once
#include <libc_shim.h>
#include <cstring>
#include <string>

// The result of a path rewrite.
//
// As long as no rewrite rule matches, `c_str()` points into the original
// path and nothing is allocated at all - only a rewrite hit allocates the
// rewritten path.  The pointer is resolved when it is used, so the result
// can be copied or moved around safely.
struct iorewrite_result {
    std::string storage;
    const char *original;
    bool rewritten;

    const char *c_str() const { return rewritten ? storage.c_str() : original; }
};

static inline iorewrite_result iorewrite0(const char * path) {
    // The empty string is used for a null path, the result always points to a
    // valid null terminated string.
    iorewrite_result result{ {}, path ? path : "", false };
    auto len = path ? strlen(path) : 0;
    if(len > 0) {
        for(auto&& kv : shim::rewrite_filesystem_access) {
            if (path[0] != '/' && kv.first == ".") {
                result.storage = kv.second + path;
                result.rewritten = true;
                return result;
            }
            if (len >= kv.first.size() && !memcmp(path, kv.first.data(), kv.first.size()) && kv.second.rfind(kv.first.data(), 0)) {
                result.storage = kv.second + std::string(path + kv.first.length());
                result.rewritten = true;
                return result;
            }
        }
    }
    return result;
}

template<class T> struct iorewrite1;
template<class R, class ... arg > struct iorewrite1<R (*) (const char * ,arg...)> {
    template<R(*org)(const char *, arg...)> static R rewrite(const char *path1, arg...a) {
        auto rewritten = iorewrite0(path1);
        return org(rewritten.c_str(), a...);
    }
};

template<class R, class ... arg > struct iorewrite1<R (*) (const char *,arg...) noexcept> : iorewrite1<R (*)(const char *,arg...)> {};
template<class R, class ... arg > struct iorewrite1<R(const char *,arg...)> : iorewrite1<R (*)(const char *,arg...)> {};
template<class R, class ... arg > struct iorewrite1<R(const char *,arg...) noexcept> : iorewrite1<R (*)(const char *,arg...)> {};

template<class T> struct iorewrite2;
template<class R, class ... arg > struct iorewrite2<R (*) (const char *,const char *,arg...)> {
    template<R(*org)(const char *,const char *,arg...)> static R rewrite(const char *path1, const char *path2, arg...a) {
        auto rewritten1 = iorewrite0(path1);
        auto rewritten2 = iorewrite0(path2);
        return org(rewritten1.c_str(), rewritten2.c_str(), a...);
    }
};

template<class R, class ... arg > struct iorewrite2<R (*) (const char *,const char *,arg...) noexcept> : iorewrite2<R (*)(const char *,const char *,arg...)> {};
template<class R, class ... arg > struct iorewrite2<R(const char *,const char *,arg...)> : iorewrite2<R (*)(const char *,const char *,arg...)> {};
template<class R, class ... arg > struct iorewrite2<R(const char *,const char *,arg...) noexcept> : iorewrite2<R (*)(const char *,const char *,arg...)> {};

#define IOREWRITE1(func) (iorewrite1<decltype(func)>::rewrite<func>)
#define IOREWRITE2(func) (iorewrite2<decltype(func)>::rewrite<func>)
