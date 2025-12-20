add_library(SFFFormulations
    MidedgeAngleSinFormulation.cpp
    MidedgeAngleSinFormulation.h
    MidedgeAngleTanFormulation.cpp
    MidedgeAngleTanFormulation.h
    MidedgeAverageFormulation.cpp
    MidedgeAverageFormulation.h
    SecondFundamentalFormDiscretization.cpp
    SecondFundamentalFormDiscretization.h
)

target_include_directories(SFFFormulations PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/)
target_link_libraries(SFFFormulations eigen)
