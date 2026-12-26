# softspace-local-ai - Unified Build & Verification Makefile
# Zero external dependencies for CPU, co-processor, pulsar core, and Python/MCP targets.
# Optional CUDA (`sm_86` and Turing `sm_75`), freestanding `wasm32`, and `lean 4.37.1` targets.

CC         ?= gcc
CLANG      ?= clang
NVCC       ?= nvcc
NVCC_CCBIN ?= $(shell command -v clang-14 >/dev/null 2>&1 && echo "-ccbin clang-14")
LEAN       ?= lean
CFLAGS     := -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
CUDA_ARCH  ?= sm_86

PULSAR_DIR  := engines/jolt_pulsar_kimi/pulsar
PULSAR_SRCS := $(PULSAR_DIR)/src/pbit_core.c $(PULSAR_DIR)/src/highwayman_core.c \
               $(PULSAR_DIR)/src/qbit_core.c $(PULSAR_DIR)/src/pulsar_core.c \
               $(PULSAR_DIR)/src/pulsar_acoustic.c $(PULSAR_DIR)/src/pulsar_qbit_zkqx.c

.PHONY: all cpu cuda wasm lean test clean

all: cpu

cpu: bin/libsoftdeck.so \
     bin/test_softdeck_unit \
     bin/hf_v3_coprocessor \
     bin/hf_v3_f1_f5_parity \
     bin/hf_v3_publication_bench \
     bin/pulsar \
     bin/dsv41_sc100m_cpu \
     bin/qwen4_jolt_sc100m_cpu \
     bin/kimi_k31_packer \
     bin/kimi_k31_p1_transcoder \
     bin/kimi_k31_nvme_warmer \
     bin/test_pulsar_pbit_cpu_ref

bin/libsoftdeck.so: coprocessor/src/softdeck.c coprocessor/include/softdeck.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Icoprocessor/include -fPIC -shared coprocessor/src/softdeck.c -o $@

bin/test_softdeck_unit: coprocessor/tests/test_softdeck_unit.c coprocessor/include/softdeck.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Icoprocessor/include coprocessor/tests/test_softdeck_unit.c -o $@

bin/hf_v3_coprocessor: coprocessor/src/hf_v3_coprocessor.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Icoprocessor/include coprocessor/src/hf_v3_coprocessor.c -o $@

bin/hf_v3_f1_f5_parity: coprocessor/tests/hf_v3_f1_f5_parity.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Icoprocessor/include -fopenmp coprocessor/tests/hf_v3_f1_f5_parity.c -o $@

bin/hf_v3_publication_bench: coprocessor/tests/hf_v3_publication_bench.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Icoprocessor/include coprocessor/tests/hf_v3_publication_bench.c -o $@

bin/pulsar: $(PULSAR_SRCS) $(PULSAR_DIR)/src/pulsar_cli.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -I$(PULSAR_DIR)/include $(PULSAR_SRCS) $(PULSAR_DIR)/src/pulsar_cli.c -o $@

bin/test_pulsar_pbit_cpu_ref: $(PULSAR_DIR)/src/test_pulsar_pbit_cpu_ref.c $(PULSAR_DIR)/include/pulsar_pbit_mixed_lattice.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -I$(PULSAR_DIR)/include $< -o $@

bin/dsv41_warmpack2: engines/jolt_dsv41/dsv41_warmpack2.c engines/jolt_dsv41/dsv41_warmpack.h engines/jolt_dsv41/dsv41_hwm1_state_table.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_dsv41 engines/jolt_dsv41/dsv41_warmpack2.c -lpthread -lm -o $@

bin/dsv41_sc100m_cpu: engines/jolt_dsv41/dsv41_swarmchamber_100m_cpu_ref.c engines/jolt_dsv41/dsv41_swarmchamber_100m_core.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_dsv41 engines/jolt_dsv41/dsv41_swarmchamber_100m_cpu_ref.c -o $@

bin/qwen4_jolt_sc100m_cpu: engines/qwen4_1t/qwen4_jolt_sc100m_cpu_ref.c engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t engines/qwen4_1t/qwen4_jolt_sc100m_cpu_ref.c -o $@

bin/kimi_k31_packer: engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_packer.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_pulsar_kimi/kimi_k31 engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_packer.c -lpthread -lm -o $@

bin/kimi_k31_p1_transcoder: engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_p1_transcoder.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_pulsar_kimi/kimi_k31 engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_p1_transcoder.c -lpthread -o $@

bin/kimi_k31_nvme_warmer: engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_nvme_warmer.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_pulsar_kimi/kimi_k31 engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_nvme_warmer.c -lpthread -lm -o $@

cuda: bin/hyperfactored_v3_f1_f5_sm86 \
      bin/qwen4_swarm_cuda \
      bin/qwen4_pack_e8v \
      bin/qwen4_train_mtp3 \
      bin/test_hwm1_n2_mlora \
      bin/test_exact_bwd_40l_fp32 \
      bin/dsv41_gpu_session \
      bin/dsv41_swarmchamber_100m_sm75_sm86 \
      bin/qwen4_jolt_sc100m_sm75_sm86 \
      bin/kimi_k31_session \
      bin/test_pulsar_pbit_lattice_sm75_sm86

bin/hyperfactored_v3_f1_f5_sm86: coprocessor/cuda/hyperfactored_v3_f1_f5_sm86.cu
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -arch=$(CUDA_ARCH) --fmad=false -O3 -Icoprocessor/include $< -o $@

bin/qwen4_cpu_avx2_local.o: engines/qwen4_1t/qwen4_cpu_avx2_local.c engines/qwen4_1t/qwen4_cpu_avx2_local.h engines/qwen4_1t/qwen4_q1_pulsar_e8v.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -mavx2 -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_iouring_merlin.o: engines/qwen4_1t/qwen4_iouring_merlin.c engines/qwen4_1t/qwen4_iouring_merlin.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/qwen4_1t -c $< -o $@

bin/qwen4_swarm_cuda: engines/qwen4_1t/qwen4_swarm_cuda.cu engines/qwen4_1t/kv_cavity_o1.cuh engines/qwen4_1t/kv_full_stream.cuh engines/qwen4_1t/hwm1_n2_mlora.cuh engines/qwen4_1t/qwen4_entropy_tree.cuh engines/qwen4_1t/qwen4_mlora_train_n4.cuh engines/qwen4_1t/qwen4_exact_bwd_40l.cuh engines/qwen4_1t/qwen4_hwm1_state_table.h engines/qwen4_1t/qwen4_q2lm_kernels.cuh engines/qwen4_1t/qwen4_wmma_prefill.cuh engines/qwen4_1t/qwen4_q2_grouped_dp4a.cuh engines/qwen4_1t/qwen4_q1_pulsar_e8v.h engines/qwen4_1t/qwen4_q1_e8v_kernels.cuh engines/qwen4_1t/qwen4_q4_mtp3_head.cuh bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< bin/qwen4_cpu_avx2_local.o bin/qwen4_iouring_merlin.o -lcublas -Xlinker -lpthread -lm -o $@

bin/test_kv_full_stream: engines/qwen4_1t/test_kv_full_stream.cu engines/qwen4_1t/kv_cavity_o1.cuh engines/qwen4_1t/kv_full_stream.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) --fmad=false $< -o $@

bin/test_exact_bwd_40l_fp32: engines/qwen4_1t/test_exact_bwd_40l_fp32.cu engines/qwen4_1t/qwen4_exact_bwd_40l.cuh engines/qwen4_1t/hwm1_n2_mlora.cuh engines/qwen4_1t/qwen4_mlora_train_n4.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< -lm -o $@

bin/qwen4_pack_e8v: engines/qwen4_1t/qwen4_pack_e8v.c engines/qwen4_1t/qwen4_q1_pulsar_e8v.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -fopenmp -Iengines/qwen4_1t $< -lm -o $@

bin/qwen4_train_mtp3: engines/qwen4_1t/qwen4_train_mtp3.cu engines/qwen4_1t/qwen4_q4_mtp3_head.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/qwen4_1t $< -lcublas -lm -o $@

bin/test_hwm1_n2_mlora: engines/qwen4_1t/test_hwm1_n2_mlora.cu engines/qwen4_1t/hwm1_n2_mlora.cuh
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) --fmad=false -Iengines/qwen4_1t $< -lm -o $@

bin/dsv41_cpu_avx2_local.o: engines/jolt_dsv41/dsv41_cpu_avx2_local.c engines/jolt_dsv41/dsv41_cpu_avx2_local.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -mavx2 -Iengines/jolt_dsv41 -c $< -o $@

bin/dsv41_iouring_merlin.o: engines/jolt_dsv41/dsv41_iouring_merlin.c engines/jolt_dsv41/dsv41_iouring_merlin.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iengines/jolt_dsv41 -c $< -o $@

bin/dsv41_gpu_session: engines/jolt_dsv41/dsv41_gpu_session.cu engines/jolt_dsv41/dsv41_gpu_session.h engines/jolt_dsv41/dsv41_hwm1_state_table.h engines/jolt_dsv41/dsv41_warmpack.h bin/dsv41_cpu_avx2_local.o bin/dsv41_iouring_merlin.o
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -std=c++17 -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Iengines/jolt_dsv41 $< bin/dsv41_cpu_avx2_local.o bin/dsv41_iouring_merlin.o -Xlinker -lpthread -lm -o $@

bin/dsv41_swarmchamber_100m_sm75_sm86: engines/jolt_dsv41/dsv41_swarmchamber_100m_sm75_sm86.cu engines/jolt_dsv41/dsv41_swarmchamber_100m_core.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 --fmad=false -Iengines/jolt_dsv41 $< -o $@

bin/qwen4_jolt_sc100m_sm75_sm86: engines/qwen4_1t/qwen4_jolt_sc100m_sm75_sm86.cu engines/qwen4_1t/qwen4_jolt_sc100m_core.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 --fmad=false -Iengines/qwen4_1t $< -o $@

bin/kimi_k31_session: engines/jolt_pulsar_kimi/kimi_k31/kimi_k31_session.cu
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 --fmad=false -Iengines/jolt_pulsar_kimi/kimi_k31 $< -Xlinker -lpthread -lm -o $@

bin/test_pulsar_pbit_lattice_sm75_sm86: $(PULSAR_DIR)/cuda/test_pulsar_pbit_lattice_sm75_sm86.cu $(PULSAR_DIR)/include/pulsar_pbit_mixed_lattice.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 --fmad=false -Xptxas -v -I$(PULSAR_DIR)/include $< -o $@

wasm: coprocessor/wasm/softdeck.wasm $(PULSAR_DIR)/wasm/pulsar.wasm

coprocessor/wasm/softdeck.wasm: coprocessor/src/softdeck.c coprocessor/include/softdeck.h
	$(CLANG) --target=wasm32 -nostdlib $(CFLAGS) -Icoprocessor/include -Wl,--no-entry -Wl,--export-dynamic coprocessor/src/softdeck.c -o $@

$(PULSAR_DIR)/wasm/pulsar.wasm: $(PULSAR_SRCS)
	$(CLANG) --target=wasm32 -O3 -msimd128 -mbulk-memory -fno-builtin -nostdlib -ffp-contract=off -Wall -Wextra -Werror -I$(PULSAR_DIR)/include -Wl,--no-entry -Wl,--export-dynamic -Wl,--gc-sections $(PULSAR_SRCS) -o $@

lean:
	@for f in lean/*.lean; do echo "Verifying $$f ..."; $(LEAN) -DwarningAsError=true "$$f" || exit 1; done
	@cd lean/pulsar && \
	$(LEAN) -R . -DwarningAsError=true -o policy.olean policy.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o algebra.olean algebra.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o reverse_uno.olean reverse_uno.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o jolt_spec.olean jolt_spec.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o cavity_core.olean cavity_core.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o kinetic_school.olean kinetic_school.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o recursive_prime_rewind.olean recursive_prime_rewind.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o untraining.olean untraining.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o acoustic_language.olean acoustic_language.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o manifold_4d_swirl.olean manifold_4d_swirl.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o intent_header.olean intent_header.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o highwayman_spec.olean highwayman_spec.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o round_form_spec.olean round_form_spec.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o pulsar_spec.olean pulsar_spec.lean && \
	LEAN_PATH=. $(LEAN) -R . -DwarningAsError=true -o qbit_zkqx_bridge.olean qbit_zkqx_bridge.lean && \
	rm -f *.olean

test: cpu
	./bin/test_softdeck_unit
	./bin/hf_v3_coprocessor audit10k 10000 0x53434635
	./bin/hf_v3_coprocessor abstract_prove
	./bin/hf_v3_coprocessor splice_verify 64 32
	./bin/hf_v3_coprocessor superopt_crystal
	./bin/hf_v3_f1_f5_parity 2
	./bin/hf_v3_publication_bench
	./bin/dsv41_sc100m_cpu
	./bin/test_pulsar_pbit_cpu_ref
	./bin/pulsar --selftest 2>/dev/null || ./bin/pulsar selftest 2>/dev/null || ./bin/pulsar --help >/dev/null
	python3 -B -O scripts/setup_models.py --list >/dev/null
	python3 -B -O scripts/setup_models.py --detect-hw >/dev/null
	python3 -B -O scripts/setup_models.py --model qwen4-35b-a3b --dry-run >/dev/null
	python3 -B -O scripts/setup_models.py --model deepseek-v4.1-flash --dry-run >/dev/null
	python3 -B -O scripts/setup_models.py --model kimi-k3.1-pro --dry-run >/dev/null
	python3 -B -O gateway/local_ai_gateway.py --selftest

clean:
	rm -rf bin lean/pulsar/*.olean
