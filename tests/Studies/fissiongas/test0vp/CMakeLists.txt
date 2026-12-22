# Variable-pressure grand-potential fission-gas verification study:
# zero-offset vdW and Carnahan-Starling hard-sphere EOS with ternary ideal-solution matrix.
# FissionGasCoefficients.hpp is generated from coefficients.json in the build directory.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json)
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${BUILD_SCRIPT_DIR}/GenerateCoefficient.py -r -f
            ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    RESULT_VARIABLE generation_result)
if(NOT generation_result EQUAL 0)
    message(FATAL_ERROR "GenerateCoefficient.py failed in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()

set(CURRENT_EXE FissionGas2Dtest0vp)

# Short static Laplace-Young verification run (vdW EOS, implicit Euler).
create_test("${CURRENT_EXE}" "${CURRENT_EXE}" FALSE "2D FISSIONGAS" 2
    -t 5 -dt 0.5 -dtmax 1 -dx 1)
fissiongas_clean_saves("${CURRENT_EXE}")

# Same short run with the conservative BDF2 scheme (-mbdf2, outputs in SavesBDF2).
fissiongas_bdf2_test("${CURRENT_EXE}" 2 -t 5 -dt 0.5 -dtmax 1 -dx 1)

# Static Laplace-Young verification run with the Carnahan-Starling EOS (outputs in SavesCS).
fissiongas_variant_test("${CURRENT_EXE}CS" "${CURRENT_EXE}" 2 SavesCS
    -eos cs -o SavesCS -t 5 -dt 0.5 -dtmax 1 -dx 1)

# Overpressurized relaxation run (open mu_v = 0 walls, gas strictly conserved, outputs in
# SavesOverP).
fissiongas_variant_test("${CURRENT_EXE}OverP" "${CURRENT_EXE}" 2 SavesOverP
    -case overpressurized -o SavesOverP -t 10 -dt 0.2 -dtmax 1 -dx 1)

# Reference comparisons of the species inventories and bubble integrals.
create_col_comparison("Compare${CURRENT_EXE}" "time_specialized.csv"
    "Saves/VariablePressure/time_specialized.csv" "2;3;11;12;13;14" relativeEpsilon 1e-6 FALSE
    "${CURRENT_EXE}" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}BDF2" "bdf2_time_specialized.csv"
    "SavesBDF2/VariablePressure/time_specialized.csv" "2;3;11;12;13;14" relativeEpsilon 1e-6 FALSE
    "${CURRENT_EXE}BDF2" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}CS" "cs_time_specialized.csv"
    "SavesCS/VariablePressure/time_specialized.csv" "2;3;11;12;13;14" relativeEpsilon 1e-6 FALSE
    "${CURRENT_EXE}CS" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}OverP" "overp_time_specialized.csv"
    "SavesOverP/VariablePressure/time_specialized.csv" "2;3;11;12;13;14" relativeEpsilon 1e-6 FALSE
    "${CURRENT_EXE}OverP" "2D FISSIONGAS")

# Conservation of the species (columns rho_v_integral and rho_g_integral), without reference.
fissiongas_inventory_check("${CURRENT_EXE}VacInventory" "${CURRENT_EXE}"
    "Saves/VariablePressure/time_specialized.csv" rho_v_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}GasInventory" "${CURRENT_EXE}"
    "Saves/VariablePressure/time_specialized.csv" rho_g_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}BDF2VacInventory" "${CURRENT_EXE}BDF2"
    "SavesBDF2/VariablePressure/time_specialized.csv" rho_v_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}BDF2GasInventory" "${CURRENT_EXE}BDF2"
    "SavesBDF2/VariablePressure/time_specialized.csv" rho_g_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}CSVacInventory" "${CURRENT_EXE}CS"
    "SavesCS/VariablePressure/time_specialized.csv" rho_v_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}CSGasInventory" "${CURRENT_EXE}CS"
    "SavesCS/VariablePressure/time_specialized.csv" rho_g_integral 1e-11)
fissiongas_inventory_check("${CURRENT_EXE}OverPGasInventory" "${CURRENT_EXE}OverP"
    "SavesOverP/VariablePressure/time_specialized.csv" rho_g_integral 1e-11)

# Post-processing script (python3 verify_variable_pressure.py in the build directory) for manual
# verification of static, overpressurized and two_bubble runs, and for the long benchmark below.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/verify_variable_pressure.py
               ${CMAKE_CURRENT_BINARY_DIR}/verify_variable_pressure.py COPYONLY)

# Long overpressurized relaxation benchmark (FISSIONGAS_LONG_TESTS=ON), in the subdirectory long.
if(FISSIONGAS_LONG_TESTS)
    set(long_dir ${CMAKE_CURRENT_BINARY_DIR}/long)
    file(MAKE_DIRECTORY ${long_dir})
    set(long_test ${CURRENT_EXE}OverPLong)
    add_test(NAME ${long_test}Clean COMMAND ${CMAKE_COMMAND} -E remove_directory SavesOverPLong
             WORKING_DIRECTORY ${long_dir})
    add_test(NAME ${long_test}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:${CURRENT_EXE}> ${MPIEXEC_POSTFLAGS}
                     -case overpressurized -mbdf2 -o SavesOverPLong -t 200 -dt 0.2 -dtmax 5 -dx 0.5
             WORKING_DIRECTORY ${long_dir})
    add_test(NAME ${long_test}Check
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/verify_variable_pressure.py
                     --mode overpressurized --check-equil 0.05
                     --csv SavesOverPLong/VariablePressure/time_specialized.csv
             WORKING_DIRECTORY ${long_dir})
    set_tests_properties(${long_test}Clean PROPERTIES FIXTURES_SETUP ${long_test}Saves)
    set_tests_properties(${long_test} PROPERTIES FIXTURES_REQUIRED ${long_test}Saves
                         FIXTURES_SETUP ${long_test}Run)
    set_tests_properties(${long_test}Check PROPERTIES FIXTURES_REQUIRED ${long_test}Run)
    set_tests_properties(${long_test} ${long_test}Check PROPERTIES LABELS "2D FISSIONGAS LONG")
endif()
