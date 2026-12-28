execute_process(COMMAND ${Python3_EXECUTABLE} ${BUILD_SCRIPT_DIR}/GenerateCoefficient.py -r -f ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

create_test("FFT2DDendriticGrowth" "FFT2DDendriticGrowth" FALSE "2D EXE FFT" 1)
set_tests_properties("FFT2DDendriticGrowth" PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_enthalpy.json
               ${CMAKE_CURRENT_BINARY_DIR}/equations_enthalpy.json COPYONLY)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/equations_enthalpy.json
               ${CMAKE_CURRENT_BINARY_DIR}/np4/equations_enthalpy.json COPYONLY)
add_test(NAME "FFT2DDendriticGrowth_np4"
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                 ${CMAKE_CURRENT_BINARY_DIR}/FFT2DDendriticGrowth ${MPIEXEC_POSTFLAGS}
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/np4)
set_tests_properties("FFT2DDendriticGrowth_np4" PROPERTIES
                     LABELS "2D EXE FFT" PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")
