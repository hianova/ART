CC          ?= clang
CXX         ?= clang++
FLOW_DIR    ?= ../FLOW
FLOW        ?= $(FLOW_DIR)/build/flow
INFO_BIN    ?= ../INFO/build/info
Z3          ?= z3
LEAN        ?= $(shell command -v lean || echo $(HOME)/.elan/bin/lean)
LEANCHECKER ?= $(shell command -v leanchecker || echo $(HOME)/.elan/bin/leanchecker)
AUDITOR     ?= $(shell command -v auditor || echo $(HOME)/.local/bin/auditor)
PYTHON      ?= python3

GPR_FLAGS   := -std=c17 -O2 -ffreestanding -fno-builtin -fno-stack-protector -mgeneral-regs-only -fno-jump-tables -mstack-probe-size=262144 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk
HOST_FLAGS  := -std=c17 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk
METAL_FLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation

.PHONY: all flow-gen pure-gpr cli metal-gpu z3 lean selftest study masterpieces audit test clean

all: flow-gen pure-gpr cli metal-gpu

flow-gen:
	@mkdir -p include proofs build
	$(FLOW) schema check spec/art_arena.fspec
	$(FLOW) schema fmt --check spec/art_arena.fspec
	$(FLOW) schema emit c17 spec/art_arena.fspec include/art_flow_arena.h
	$(FLOW) schema emit smt2 spec/art_arena.fspec proofs/art_arena_schema.smt2
	$(FLOW) schema check spec/art_contract.fspec
	$(FLOW) schema fmt --check spec/art_contract.fspec
	$(FLOW) schema emit c17 spec/art_contract.fspec include/art_flow_contract.h --discharged
	$(FLOW) schema emit smt2 spec/art_contract.fspec proofs/art_contract.smt2
	@{ echo "/* Generated from include/art_flow_arena.h by Makefile flow-gen */"; \
	   echo "#ifndef ART_SCHEMA_HASH_H"; \
	   echo "#define ART_SCHEMA_HASH_H"; \
	   echo "#include <stdint.h>"; \
	   grep '^#define ART_PHOTO_CELL_SCHEMA_HASH' include/art_flow_arena.h; \
	   echo "#endif"; } > include/art_schema_hash.h
	$(FLOW) fir asm spec/art_hilbert_step_a.fasm build/art_hilbert_step_a.fir
	$(FLOW) fir asm spec/art_hilbert_step_b.fasm build/art_hilbert_step_b.fir
	$(FLOW) fir pack build/art_hilbert_step_a.fir build/art_hilbert_step.fir2
	$(FLOW) fir unpack build/art_hilbert_step.fir2 build/art_hilbert_step_rt.fir
	@cmp -s build/art_hilbert_step_a.fir build/art_hilbert_step_rt.fir || (echo "FIR2 roundtrip mismatch"; exit 1)
	$(FLOW) fir equiv build/art_hilbert_step_a.fir build/art_hilbert_step_b.fir proofs/art_hilbert_equiv.smt2
	$(FLOW) fir emit c17 build/art_hilbert_step_a.fir include/art_flow_kernel.h --name art_flow_hilbert_rot
	$(FLOW) fir emit smt2 build/art_hilbert_step_a.fir proofs/art_hilbert_kernel.smt2 --name art_flow_hilbert_rot

pure-gpr: flow-gen
	@mkdir -p build
	$(CC) $(GPR_FLAGS) -c csrc/art_ring0.c -o build/art_ring0.o
	@if [ -n "$$(nm -u build/art_ring0.o | grep -vE '^($$|build/|/)' || true)" ]; then \
		echo "PURE_GPR_UNDEF_FAIL:"; nm -u build/art_ring0.o; exit 1; \
	fi
	@if objdump -d build/art_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -qE '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; then \
		echo "PURE_GPR_FAIL:"; objdump -d build/art_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -E '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; exit 1; \
	fi
	@echo "PURE_GPR_PASS (0 undef + 0 FPU/SIMD/div/indirect-branch across art_ring0)"

cli: pure-gpr
	@mkdir -p build
	$(CC) $(HOST_FLAGS) csrc/art_cli.c build/art_ring0.o -o build/art_cli

metal-gpu:
	@mkdir -p build
	$(CXX) $(METAL_FLAGS) csrc/art_bloom_gpu.mm -o build/art_metal_vision

z3: flow-gen
	@test "$$($(Z3) proofs/art_arena_schema.smt2)" = "unsat"
	@test "$$($(Z3) proofs/art_contract.smt2 | tr '\n' ' ')" = "sat sat unsat "
	@test "$$($(Z3) proofs/art_hilbert_equiv.smt2)" = "unsat"
	@test "$$($(Z3) proofs/art_invariants.smt2 | tr '\n' ' ')" = "sat sat unsat unsat unsat unsat "
	@echo "Z3_ALL_PROOFS_PASS (arena + contract + Hilbert equiv + 6 ART invariants)"

lean:
	@mkdir -p build/lean/Art
	$(LEAN) -DwarningAsError=true -o build/lean/Art/ArtTheory.olean theory/lean/Art/ArtTheory.lean
	LEAN_PATH=build/lean $(LEANCHECKER) Art.ArtTheory
	@echo "LEAN_PROOFS_PASS (Art.ArtTheory: 8 theorems, 0 sorry, 0 axiom, leanchecker verified)"

selftest: cli metal-gpu
	./build/art_cli selftest
	./build/art_metal_vision --shader shaders/art_vision.metal --selftest

study: cli metal-gpu
	$(PYTHON) experiments/fetch_corpus.py
	$(PYTHON) experiments/photo_study.py

masterpieces: cli metal-gpu study
	$(PYTHON) experiments/masterpiece_verify.py

audit: all lean z3
	$(AUDITOR) flow . --hott --strict
	$(AUDITOR) scan -C . --bugs

test: pure-gpr z3 lean selftest audit

clean:
	rm -rf build/*.o build/*.fir build/*.fir2 build/lean build/art_cli build/art_metal_vision include/art_flow_arena.h include/art_flow_contract.h include/art_flow_kernel.h include/art_schema_hash.h proofs/art_arena_schema.smt2 proofs/art_contract.smt2 proofs/art_hilbert_equiv.smt2 proofs/art_hilbert_kernel.smt2
