execute_process(COMMAND ${Python3_EXECUTABLE} ${BUILD_SCRIPT_DIR}/GenerateCoefficient.py -r -f ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

create_test("FFT2DMechanicsInclusion" "FFT2DMechanicsInclusion" FALSE "2D EXE FFT" 1)
set_tests_properties("FFT2DMechanicsInclusion" PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
add_test(NAME "FFT2DMechanicsInclusion_np4"
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                 ${CMAKE_CURRENT_BINARY_DIR}/FFT2DMechanicsInclusion ${MPIEXEC_POSTFLAGS}
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
set_tests_properties("FFT2DMechanicsInclusion_np4" PROPERTIES
                     LABELS "2D EXE FFT" PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")
