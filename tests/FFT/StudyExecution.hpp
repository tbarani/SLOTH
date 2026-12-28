#pragma once

#include <mpi.h>

#include <string>
#include <string_view>

#include "alouette/core/Runtime.h"

// Call after Sloth::Init and before the first FFT engine initializes Kokkos.
inline std::string study_execution(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--cuda") {
      // These small MPI tests deliberately allow multiple ranks on one GPU.
      alouette::Runtime::configureDevice(reinterpret_cast<void*>(MPI_COMM_WORLD), true);
      return "cuda";
    }
  }
  return "host";
}
