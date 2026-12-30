CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=gnu11
LDFLAGS ?= -lm

BUILD_DIR := build

.PHONY: all exp6 exp9 vad audit test clean

all: exp6 exp9 vad

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

exp6: $(BUILD_DIR)/exp6_c99_llm_microbench
$(BUILD_DIR)/exp6_c99_llm_microbench: c99/exp6_c99_llm_microbench.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

exp9: $(BUILD_DIR)/exp9_shift_bias_and_grouped_c99
$(BUILD_DIR)/exp9_shift_bias_and_grouped_c99: c99/exp9_shift_bias_and_grouped_c99.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

vad: $(BUILD_DIR)/btc_ssm_vad
$(BUILD_DIR)/btc_ssm_vad: c99/vad/btc_ssm_vad.c c99/vad/btc_ssm_weights.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Ic99/vad $< -o $@ $(LDFLAGS)

audit: all
	@echo "=== Assembly Audit: btc15_ssm_decode_step (Exp. 6) ==="
	@objdump -d $(BUILD_DIR)/exp6_c99_llm_microbench | awk '/<btc15_ssm_decode_step>:/,/^$$/' | \
		awk '{n++} /\b(mul|imul|vmul|pmul|vpmul|addss|mulss|addps|mulps|vfmadd)/{m++} END{printf "insns=%d mul_or_float=%d\n", n+0, m+0}'
	@echo "=== Assembly Audit: btc10_grouped_imm_step (Exp. 9) ==="
	@objdump -d $(BUILD_DIR)/exp9_shift_bias_and_grouped_c99 | awk '/<btc10_grouped_imm_step>:/,/^$$/' | \
		awk '{n++} /\b(mul|imul|vmul|pmul|vpmul|vpsravd|addss|mulss|addps|mulps)/{m++} END{printf "insns=%d mul_float_or_vpsravd=%d\n", n+0, m+0}'
	@echo "=== Assembly Audit: btc_vad_step (Real-Audio VAD) ==="
	@objdump -d $(BUILD_DIR)/btc_ssm_vad | awk '/<btc_vad_step>:/,/^$$/' | \
		awk '{n++} /\b(mul|imul|vmul|pmul|vpmul|addss|mulss|addps|mulps)/{m++} END{printf "insns=%d mul_or_float=%d\n", n+0, m+0}'

test: all audit
	@echo "=== Running Exp. 9 (Q12 16,384-step bias audit + grouped immediate AVX2) ==="
	./$(BUILD_DIR)/exp9_shift_bias_and_grouped_c99

clean:
	rm -rf $(BUILD_DIR)
