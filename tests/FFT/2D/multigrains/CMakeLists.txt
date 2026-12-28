create_test("FFT2DMultigrains" "FFT2DMultigrains" FALSE "2D EXE FFT" 1)
set_tests_properties("FFT2DMultigrains" PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
configure_file(${CMAKE_SOURCE_DIR}/tests/Studies/multigrains/test1/initial-grain.txt
               ${CMAKE_CURRENT_BINARY_DIR}/initial-grain.txt COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_grains.json
               ${CMAKE_CURRENT_BINARY_DIR}/equations_grains.json COPYONLY)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
configure_file(${CMAKE_SOURCE_DIR}/tests/Studies/multigrains/test1/initial-grain.txt
               ${CMAKE_CURRENT_BINARY_DIR}/np4/initial-grain.txt COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_grains.json
               ${CMAKE_CURRENT_BINARY_DIR}/np4/equations_grains.json COPYONLY)
add_test(NAME "FFT2DMultigrains_np4"
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                 ${CMAKE_CURRENT_BINARY_DIR}/FFT2DMultigrains ${MPIEXEC_POSTFLAGS}
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
set_tests_properties("FFT2DMultigrains_np4" PROPERTIES
                     LABELS "2D EXE FFT" PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")
add_fft_cuda_study(FFT2DMultigrains initial-grain.txt equations_grains.json)
