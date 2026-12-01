// Warning macros Pinocchio expects from its build, for the header only use through BuildPinocchio.cmake.
#ifndef BLITZ_PINOCCHIO_WARNING_HPP
#define BLITZ_PINOCCHIO_WARNING_HPP

#define PINOCCHIO_WARN_STRINGISE_IMPL(x) #x
#define PINOCCHIO_WARN_STRINGISE(x) PINOCCHIO_WARN_STRINGISE_IMPL(x)
#define PINOCCHIO_WARN(exp) ("WARNING: " exp)

#endif
