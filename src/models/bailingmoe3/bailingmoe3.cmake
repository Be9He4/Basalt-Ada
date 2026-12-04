# src/models/bailingmoe3/bailingmoe3.cmake - bailingmoe3 (Ling-3.2-Air) CUDA kernels, model adapter, and tests.

add_library(bailingmoe3_kernels STATIC
  src/models/bailingmoe3/kernels/ops.cu
  src/models/bailingmoe3/kernels/kda.cu
  src/models/bailingmoe3/kernels/mla.cu
  src/models/bailingmoe3/kernels/zha_mla.cu
)
target_include_directories(bailingmoe3_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bailingmoe3_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_bailingmoe3 STATIC
  src/models/bailingmoe3/adapter.cpp
  src/models/bailingmoe3/pack.cpp
  src/models/bailingmoe3/model.cpp
  src/models/bailingmoe3/prefill_moe.cpp
  src/models/bailingmoe3/zha_mla_state.cpp
  src/models/bailingmoe3/session.cpp
)
target_include_directories(model_bailingmoe3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories})
target_link_libraries(model_bailingmoe3 PUBLIC
  model tokenizer engine_session bailingmoe3_kernels expert_tier tiers mmq kernels kernels_cpu core vision_cuda ${_gpu_runtime_target} ${_gpu_blas_target})

if(BUILD_TESTING)
  add_executable(bailingmoe3_meta_test src/models/bailingmoe3/meta_test.cpp src/models/bailingmoe3/pack.cpp)
  target_include_directories(bailingmoe3_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(bailingmoe3_meta_test PRIVATE model core artifact platform warnings)
  basalt_cpu_test(NAME bailingmoe3_meta_test COMMAND bailingmoe3_meta_test)

  add_executable(bailingmoe3_math_test src/models/bailingmoe3/math_test.cpp)
  target_include_directories(bailingmoe3_math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(bailingmoe3_math_test PRIVATE warnings)
  basalt_cpu_test(NAME bailingmoe3_math_test COMMAND bailingmoe3_math_test)

  add_executable(bailingmoe3_kernels_parity src/models/bailingmoe3/kernels/kernels_parity.cpp)
  target_include_directories(bailingmoe3_kernels_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(bailingmoe3_kernels_parity PRIVATE bailingmoe3_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME bailingmoe3_kernels_parity COMMAND bailingmoe3_kernels_parity)
endif()
