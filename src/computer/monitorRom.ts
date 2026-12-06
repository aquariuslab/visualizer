import { assembleAq8r } from './assembler';

/**
 * Compact AQ-8R Monitor Shell ROM (100% native AQ-8R assembly running on the
 * ~1,900-junction Aquarius Theorem A10 NAND fluidic processor!).
 *
 * Commands supported natively in the ROM:
 *   echo <text>           - prints <text>
 *   fib [n]               - prints first n Fibonacci numbers mod 256 (default 14)
 *   peek <addr>           - reads RAM[addr] and prints hex + dec
 *   poke <addr> <val>     - writes RAM[addr] = val
 *   <a> +|-|^|&|| <b>     - computes 8-bit arithmetic/logic on the A10 ALU
 *   run <hex4> [hex4 ...] - loads 16-bit instructions via MMIO 0xF3..0xF5 and calls JAL 0x800
 *   help                  - prints command list
 *
 * RAM Map:
 *   0x00..0x3F : Free user RAM (for peek/poke & run programs)
 *   0x40..0x4F : Monitor scratch variables
 *   0x80..0xDF : 96-byte input line buffer
 */
export const MONITOR_ROM_SOURCE = `
; --- Boot ---
boot:
  JAL print_banner

main_loop:
  JAL print_prompt
  JAL read_line

  ; Skip leading spaces in line buffer (0x80)
  LDI R1, 0x80
  ST  R1, [0x44]
  JAL skip_spaces

  ; Empty line?
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BEQ main_loop

  ; Check if starts with digit '0'..'9' -> arithmetic expression: <a> <op> <b>
  CMPI R0, '0'
  BCC check_cmds
  CMPI R0, ':'        ; '9' + 1
  BCS check_cmds
  JMP cmd_arith

check_cmds:
  ; Dispatch on first character (e=echo, f=fib, p=peek/poke, r=run, h/?=help)
  CMPI R0, 'e'
  BEQ do_echo
  CMPI R0, 'f'
  BEQ do_fib
  CMPI R0, 'p'
  BEQ check_p
  CMPI R0, 'r'
  BEQ do_run
  CMPI R0, 'h'
  BEQ do_help
  CMPI R0, '?'
  BEQ do_help
  JMP cmd_unknown

do_echo:
  JMP cmd_echo
do_fib:
  JMP cmd_fib
do_run:
  JMP cmd_run
do_help:
  JMP cmd_help

check_p:
  ADDI R1, 1
  LDR R0, [R1]
  CMPI R0, 'e'        ; "peek"
  BEQ do_peek
  CMPI R0, 'o'        ; "poke"
  BEQ do_poke
  JMP cmd_unknown
do_peek:
  JMP cmd_peek
do_poke:
  JMP cmd_poke

; --- echo <text> ---
cmd_echo:
  JAL skip_word
  JAL skip_spaces
  LD  R1, [0x44]
echo_lp:
  LDR R0, [R1]
  CMPI R0, 0
  BEQ echo_done
  ST  R0, [0xF0]
  ADDI R1, 1
  JMP echo_lp
echo_done:
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- fib [n] ---
cmd_fib:
  JAL skip_word
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BNE fib_has_n
  LDI R0, 14          ; default 14 terms: 0 1 1 2 3 5 8 13 21 34 55 89 144 233
  JMP fib_start
fib_has_n:
  JAL parse_num
  CMPI R0, 0
  BNE fib_start
  LDI R0, 1
fib_start:
  ST  R0, [0x4A]      ; FIB_N
  LDI R0, 0
  ST  R0, [0x48]      ; FIB_A = 0
  LDI R0, 1
  ST  R0, [0x49]      ; FIB_B = 1
fib_loop:
  LD  R0, [0x48]
  JAL print_dec
  LD  R0, [0x4A]
  ADDI R0, 255        ; N--
  ST  R0, [0x4A]
  BEQ fib_done
  LDI R0, ' '
  ST  R0, [0xF0]
  ; Step (A, B) -> (B, A + B mod 256)
  LD  R0, [0x48]
  LD  R1, [0x49]
  MOV R2, R0
  ADD R2, R1
  ST  R1, [0x48]
  ST  R2, [0x49]
  JMP fib_loop
fib_done:
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- peek <addr> ---
cmd_peek:
  JAL skip_word
  JAL parse_num       ; R0 = addr
  MOV R1, R0
  LDR R0, [R1]        ; R0 = MEM[addr]
  ST  R0, [0x45]
  JAL print_hex_pref
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, '('
  ST  R0, [0xF0]
  LD  R0, [0x45]
  JAL print_dec
  LDI R0, ')'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- poke <addr> <val> ---
cmd_poke:
  JAL skip_word
  JAL parse_num
  ST  R0, [0x45]      ; addr
  JAL parse_num
  ST  R0, [0x46]      ; val
  LD  R1, [0x45]
  STR R0, [R1]        ; MEM[addr] = val
  LDI R0, 'o'
  ST  R0, [0xF0]
  LDI R0, 'k'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- arithmetic: <a> <op> <b> ---
cmd_arith:
  JAL parse_num
  ST  R0, [0x45]      ; ARG1
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]        ; OP char
  CMPI R0, 0
  BEQ arith_single
  ST  R0, [0x47]
  ADDI R1, 1
  ST  R1, [0x44]
  JAL parse_num
  ST  R0, [0x46]      ; ARG2

  LD  R0, [0x45]      ; R0 = ARG1
  LD  R1, [0x46]      ; R1 = ARG2
  LD  R2, [0x47]      ; R2 = op
  CMPI R2, '+'
  BEQ op_add
  CMPI R2, '-'
  BEQ op_sub
  CMPI R2, '^'
  BEQ op_xor
  CMPI R2, '&'
  BEQ op_and
  CMPI R2, '|'
  BEQ op_or
  JMP cmd_unknown

op_add:
  ADD R0, R1
  JMP arith_print
op_sub:
  SUB R0, R1
  JMP arith_print
op_xor:
  XOR R0, R1
  JMP arith_print
op_and:
  AND R0, R1
  JMP arith_print
op_or:
  OR  R0, R1
  JMP arith_print

arith_single:
  LD  R0, [0x45]
arith_print:
  ST  R0, [0x45]
  JAL print_dec
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, '('
  ST  R0, [0xF0]
  LD  R0, [0x45]
  JAL print_hex_pref
  LDI R0, ')'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- run <hex4> [hex4 ...] -> writes user code to 0x800.. via MMIO 0xF3..0xF5 & calls JAL 0x800 ---
cmd_run:
  JAL skip_word
  LDI R0, 0
  ST  R0, [0xF3]      ; PROG_ADDR = 0
run_parse_lp:
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BEQ run_exec
  ; Parse 4 hex digits -> high byte (0xF4), low byte (0xF5)
  JAL parse_hex_byte
  ST  R0, [0xF4]      ; PROG_HI
  JAL parse_hex_byte
  ST  R0, [0xF5]      ; PROG_LO (commits word & increments PROG_ADDR)
  JMP run_parse_lp
run_exec:
  ; Append safety RET (0xF000) after user words so return to monitor is guaranteed
  LDI R0, 0xF0
  ST  R0, [0xF4]
  LDI R0, 0x00
  ST  R0, [0xF5]
  JAL 0x800
  JMP main_loop

; --- help ---
cmd_help:
  JAL print_help
  JMP main_loop

cmd_unknown:
  LDI R0, '?'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; ============================================================================
; Subroutines (clean 4-level NAND latch hardware call stack!)
; ============================================================================

; Read one line from TERM_IN (0xF1) into RAM 0x80..0xDF with echo & backspace
read_line:
  LDI R1, 0x80        ; buffer cursor
rl_wait:
  LD  R0, [0xF2]      ; TERM_STAT
  LDI R2, 1
  AND R0, R2
  BEQ rl_wait
  LD  R0, [0xF1]      ; TERM_IN
  ; Enter (CR=13 or LF=10)?
  CMPI R0, 13
  BEQ rl_enter
  CMPI R0, 10
  BEQ rl_enter
  ; Backspace (8 or 127)?
  CMPI R0, 8
  BEQ rl_bs
  CMPI R0, 127
  BEQ rl_bs
  ; Ignore control chars < 32
  CMPI R0, 32
  BCC rl_wait
  ; Buffer full check (0xDF)
  CMPI R1, 0xDF
  BCS rl_wait
  STR R0, [R1]
  ST  R0, [0xF0]      ; echo
  ADDI R1, 1
  JMP rl_wait
rl_bs:
  CMPI R1, 0x80
  BEQ rl_wait
  ADDI R1, 255        ; R1--
  LDI R0, 8
  ST  R0, [0xF0]
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, 8
  ST  R0, [0xF0]
  JMP rl_wait
rl_enter:
  LDI R0, 0
  STR R0, [R1]        ; null terminate
  LDI R0, 10
  ST  R0, [0xF0]
  RET

skip_spaces:
  LD  R1, [0x44]
ss_lp:
  LDR R0, [R1]
  CMPI R0, ' '
  BNE ss_done
  ADDI R1, 1
  JMP ss_lp
ss_done:
  ST  R1, [0x44]
  RET

skip_word:
  LD  R1, [0x44]
sw_lp:
  LDR R0, [R1]
  CMPI R0, 0
  BEQ sw_done
  CMPI R0, ' '
  BEQ sw_done
  ADDI R1, 1
  JMP sw_lp
sw_done:
  ST  R1, [0x44]
  RET

; Parse unsigned 8-bit number (decimal or 0x hex) at [0x44] -> R0
parse_num:
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, '0'
  BNE pn_dec
  ADDI R1, 1
  LDR R2, [R1]
  CMPI R2, 'x'
  BEQ pn_is_hex
  CMPI R2, 'X'
  BEQ pn_is_hex
  JMP pn_dec
pn_is_hex:
  ADDI R1, 1
  ST  R1, [0x44]
  LDI R0, 0
  ST  R0, [0x40]      ; acc = 0
pn_hex_lp:
  LD  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble      ; returns 0..15 in R0, or 0xFF if not hex
  CMPI R0, 16
  BCS pn_hex_done
  LD  R2, [0x40]
  SHL R2
  SHL R2
  SHL R2
  SHL R2
  OR  R2, R0
  ST  R2, [0x40]
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  JMP pn_hex_lp
pn_hex_done:
  LD  R0, [0x40]
  RET

pn_dec:
  LDI R0, 0
  ST  R0, [0x40]      ; acc = 0
pn_dec_lp:
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, '0'
  BCC pn_dec_done
  CMPI R0, ':'
  BCS pn_dec_done
  ; digit = R0 - '0'
  LDI R2, '0'
  SUB R0, R2
  ; acc = acc * 10 + digit = (acc << 3) + (acc << 1) + digit
  LD  R2, [0x40]
  SHL R2              ; 2*acc
  MOV R3, R2
  SHL R3              ; 4*acc
  SHL R3              ; 8*acc
  ADD R2, R3          ; 10*acc
  ADD R2, R0
  ST  R2, [0x40]
  ADDI R1, 1
  ST  R1, [0x44]
  JMP pn_dec_lp
pn_dec_done:
  LD  R0, [0x40]
  RET

; Parse exactly 2 hex digits at [0x44] -> R0
parse_hex_byte:
  LD  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble
  CMPI R0, 16
  BCS phb_zero
  SHL R0
  SHL R0
  SHL R0
  SHL R0
  ST  R0, [0x4B]
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble
  CMPI R0, 16
  BCS phb_hi_only
  LD  R2, [0x4B]
  OR  R0, R2
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  RET
phb_hi_only:
  LD  R0, [0x4B]
  RET
phb_zero:
  LDI R0, 0
  RET

; Convert ASCII char in R0 -> 0..15 in R0 (or 0xFF if invalid)
hex_nibble:
  CMPI R0, '0'
  BCC hn_bad
  CMPI R0, ':'
  BCC hn_digit
  CMPI R0, 'A'
  BCC hn_bad
  CMPI R0, 'G'
  BCC hn_upper
  CMPI R0, 'a'
  BCC hn_bad
  CMPI R0, 'g'
  BCC hn_lower
hn_bad:
  LDI R0, 0xFF
  RET
hn_digit:
  LDI R2, '0'
  SUB R0, R2
  RET
hn_upper:
  LDI R2, 55          ; 'A' - 10
  SUB R0, R2
  RET
hn_lower:
  LDI R2, 87          ; 'a' - 10
  SUB R0, R2
  RET

; Print R0 as unsigned decimal (0..255)
print_dec:
  ST  R0, [0x40]      ; rem
  LDI R1, 0
  ST  R1, [0x41]      ; printed_nonzero flag
  ; Hundreds
  LDI R2, 0
pd_100:
  LD  R0, [0x40]
  CMPI R0, 100
  BCC pd_100_out
  LDI R3, 100
  SUB R0, R3
  ST  R0, [0x40]
  ADDI R2, 1
  JMP pd_100
pd_100_out:
  CMPI R2, 0
  BEQ pd_tens_init
  LDI R0, 1
  ST  R0, [0x41]
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_tens_init:
  LDI R2, 0
pd_10:
  LD  R0, [0x40]
  CMPI R0, 10
  BCC pd_10_out
  LDI R3, 10
  SUB R0, R3
  ST  R0, [0x40]
  ADDI R2, 1
  JMP pd_10
pd_10_out:
  CMPI R2, 0
  BNE pd_10_emit
  LD  R0, [0x41]
  CMPI R0, 0
  BEQ pd_ones
pd_10_emit:
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_ones:
  LD  R0, [0x40]
  ADDI R0, '0'
  ST  R0, [0xF0]
  RET

; Print R0 as 0xHH
print_hex_pref:
  ST  R0, [0x42]
  LDI R0, '0'
  ST  R0, [0xF0]
  LDI R0, 'x'
  ST  R0, [0xF0]
  LD  R0, [0x42]
  SHR R0
  SHR R0
  SHR R0
  SHR R0
  JAL print_hex_nib
  LD  R0, [0x42]
  LDI R1, 0x0F
  AND R0, R1
  JAL print_hex_nib
  RET

print_hex_nib:
  CMPI R0, 10
  BCC phn_d
  ADDI R0, 55         ; 'A' - 10
  ST  R0, [0xF0]
  RET
phn_d:
  ADDI R0, '0'
  ST  R0, [0xF0]
  RET

; Print null-terminated ROM string at 12-bit address (R2:R3)
print_rom_str:
prs_lp:
  LDROM R0
  CMPI R0, 0
  BEQ prs_done
  ST  R0, [0xF0]
  ADDI R3, 1
  BNE prs_lp
  ADDI R2, 1
  JMP prs_lp
prs_done:
  RET

print_banner:
  LDI R2, 0x02        ; ROM string page at 0x200
  LDI R3, 0x00        ; str_banner
  JMP print_rom_str

print_prompt:
  LDI R2, 0x02
  LDI R3, 0x10        ; str_prompt
  JMP print_rom_str

print_help:
  LDI R2, 0x02
  LDI R3, 0x14        ; str_help
  JMP print_rom_str

.org 0x200
str_banner:
  .asciz "aquarius aq-8r\\n"
.org 0x210
str_prompt:
  .asciz "> "
.org 0x214
str_help:
  .asciz "echo | fib [n] | peek a | poke a v | a op b | run hex|asm\\n"
`;

export const MONITOR_ROM_ASSEMBLED = assembleAq8r(MONITOR_ROM_SOURCE, 0);
export const MONITOR_ROM_WORDS: Uint16Array = MONITOR_ROM_ASSEMBLED.words;
