# Variable-pressure grand-potential fission-gas 5-grain Voro++ polycrystal study at T = 1800 K
# (Kim et al., Materials Theory 6:7 (2022) scale) with fission production sources (s_g, s_v in
# the matrix) and 2-level bubble-only Kelly AMR on eta_b0 (vdW and CS EOS).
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

set(CURRENT_EXE FissionGas2Dtest2vp)

# Short 2-level bubble-only AMR runs on 2 ranks (dx = 312.5 nm -> 78.125 nm, pilot = eta_b0).
# Overflow-free softplus/sigmoid ideal-solution matrix (Evf = 3.0 eV, effective Egf = 1.0 eV,
# P0 ~ 16 MPa) with quartic switching functions and Fickian Dgm = 0.330612.
# Short adaptive AMR run of the 5-grain polycrystal (vdW EOS, implicit Euler).
create_test("${CURRENT_EXE}" "${CURRENT_EXE}" FALSE "2D FISSIONGAS" 2
    -amr -elm_amr 2 -erm_amr 32 -t 4e5 -dt 5e4 -dtmax 1.5e5 -dx 312.5)
fissiongas_clean_saves("${CURRENT_EXE}")

# Same short adaptive AMR run with the conservative BDF2 scheme (-mbdf2, outputs in SavesBDF2).
fissiongas_bdf2_test("${CURRENT_EXE}" 2
    -amr -elm_amr 2 -erm_amr 32 -t 4e5 -dt 5e4 -dtmax 1.5e5 -dx 312.5)

# Same short adaptive AMR run with the Carnahan-Starling EOS (outputs in SavesCS).
fissiongas_variant_test("${CURRENT_EXE}CS" "${CURRENT_EXE}" 2 SavesCS
    -eos cs -o SavesCS -amr -elm_amr 2 -erm_amr 32 -t 4e5 -dt 5e4 -dtmax 1.5e5 -dx 312.5)

# Reference comparisons of the species inventories and bubble integrals (AMR tolerance as in
# test2).
create_col_comparison("Compare${CURRENT_EXE}" "time_specialized.csv"
    "Saves/PolycrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}BDF2" "bdf2_time_specialized.csv"
    "SavesBDF2/PolycrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}BDF2" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}CS" "cs_time_specialized.csv"
    "SavesCS/PolycrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}CS" "2D FISSIONGAS")
