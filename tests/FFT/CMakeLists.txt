function(add_fft_cuda_study name)
  if(NOT SLOTH_ALOUETTE_CUDA)
    return()
  endif()
  foreach(np IN ITEMS 1 4)
    set(work "${CMAKE_CURRENT_BINARY_DIR}/cuda_np${np}")
    file(MAKE_DIRECTORY "${work}")
    foreach(input IN LISTS ARGN)
      configure_file("${CMAKE_CURRENT_BINARY_DIR}/${input}" "${work}/${input}" COPYONLY)
    endforeach()
    add_test(NAME "${name}_cuda_np${np}"
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     "${CMAKE_CURRENT_BINARY_DIR}/${name}" ${MPIEXEC_POSTFLAGS} --cuda
             WORKING_DIRECTORY "${work}")
    set_tests_properties("${name}_cuda_np${np}" PROPERTIES LABELS "FFT;gpu"
                         PROCESSORS ${np} RESOURCE_LOCK fft_cuda ENVIRONMENT "OMP_NUM_THREADS=1")
  endforeach()
endfunction()

add_subdirectory(2D)
add_subdirectory(3D)
