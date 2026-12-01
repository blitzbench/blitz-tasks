// Deprecation macros Pinocchio expects from its build, for the header only use through BuildPinocchio.cmake.
#ifndef BLITZ_PINOCCHIO_DEPRECATED_HPP
#define BLITZ_PINOCCHIO_DEPRECATED_HPP

#define PINOCCHIO_DEPRECATED [[deprecated]]
#define PINOCCHIO_DEPRECATED_MESSAGE(message) [[deprecated(#message)]]

#if defined(__GNUC__) || defined(__clang__)
  #ifndef PINOCCHIO_PRAGMA
    #define PINOCCHIO_PRAGMA(X) _Pragma(#X)
  #endif
  #define PINOCCHIO_DEPRECATED_HEADER(MSG) PINOCCHIO_PRAGMA(GCC warning MSG)
#elif defined(_MSC_VER)
  #define PINOCCHIO_DEPRECATED_HEADER(MSG) __pragma(message("warning: " MSG))
#else
  #define PINOCCHIO_DEPRECATED_HEADER(MSG)
#endif

#endif
