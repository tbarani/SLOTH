create_test("FFT3DSintering" "FFT3DSintering" FALSE "3D EXE FFT" 1)
set_tests_properties("FFT3DSintering" PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_ac.json
               ${CMAKE_CURRENT_BINARY_DIR}/equations_ac.json COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_ch.json
               ${CMAKE_CURRENT_BINARY_DIR}/equations_ch.json COPYONLY)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_ac.json
               ${CMAKE_CURRENT_BINARY_DIR}/np4/equations_ac.json COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_ch.json
               ${CMAKE_CURRENT_BINARY_DIR}/np4/equations_ch.json COPYONLY)
add_test(NAME "FFT3DSintering_np4"
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                 ${CMAKE_CURRENT_BINARY_DIR}/FFT3DSintering ${MPIEXEC_POSTFLAGS}
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
set_tests_properties("FFT3DSintering_np4" PROPERTIES
                     LABELS "3D EXE FFT" PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")
add_fft_cuda_study(FFT3DSintering equations_ac.json equations_ch.json)
