//=- AArch64SchedFirestorm.td - Apple Firestorm Scheduling Definitions -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the machine model for Apple Firestorm (M1 P-Core).
//
// Reference & Source Attribution:
//   Apple Microarchitecture Research by Dougall Johnson
//   https://dougallj.github.io/applecpu/firestorm.html
//   https://dougallj.github.io/applecpu/firestorm-int.html
//   https://dougallj.github.io/applecpu/firestorm-simd.html
//
//===----------------------------------------------------------------------===//

def FirestormModel : SchedMachineModel {
  let IssueWidth = 8;           // 8 uops per cycle
  let MicroOpBufferSize = 330;  // Coalesced Retire Queue (ROB) = 330 entries
  let LoadLatency = 4;
  // L1 load-to-use latency.  Dougall Johnson's Firestorm/Icestorm pages
  // (https://dougallj.github.io/applecpu/firestorm.html, "Complex Latencies")
  // state verbatim: "Loads may be passed to the base address of other loads
  // with 3c latency (which is nice for linked lists), but chaining with ALU
  // operations gives a latency of 4c. (Although the second destination
  // register in an LDP always has 4c latency.)"  The 3c figure is therefore
  // the SPECIAL CASE of a load feeding another load's base address, not the
  // general case: general load->consumer latency is 4c on BOTH cores for every
  // GPR addressing mode (base, base+imm, base+reg, base+reg lsl #N, wreg sxtw).  This model previously used 3 for all loads,
  // i.e. it applied the pointer-chase special case universally and so
  // understated every load->ALU dependence by 1c.
  // Kept as a source-fidelity fix.
  let MispredictPenalty = 16;
  let CompleteModel = 0;

  list<Predicate> UnsupportedFeatures = !listconcat(SVEUnsupported.F,
                                                    PAUnsupported.F,
                                                    SMEUnsupported.F,
                                                    [HasMTE, HasCSSC]);
}

//===----------------------------------------------------------------------===//
// Define each kind of processor resource and number available on Firestorm.

// 6 INT Schedulers (BufferSizes: 24, 26, 16, 12, 28, 28)
def FireUnitI0 : ProcResource<1> { let BufferSize = 24; } // u1: ALU, Branch
def FireUnitI1 : ProcResource<1> { let BufferSize = 26; } // u2: ALU, Branch, IndBranch
def FireUnitI2 : ProcResource<1> { let BufferSize = 16; } // u3: ALU, FP->GPR
def FireUnitI3 : ProcResource<1> { let BufferSize = 12; } // u4: ALU, FP->GPR
def FireUnitI4 : ProcResource<1> { let BufferSize = 28; } // u5: ALU, MUL, DIV
def FireUnitI5 : ProcResource<1> { let BufferSize = 28; } // u6: ALU, MUL, MADD, CRC
def FireUnitI  : ProcResource<6> { let BufferSize = 134; }

// Multiply execution ports (u5, u6 = FireUnitI4, FireUnitI5)
def FireUnitIMul : ProcResource<2> { let BufferSize = 56; }

// Branch execution ports (u1, u2 = FireUnitI0, FireUnitI1)
def FireUnitBranch : ProcResource<2> { let BufferSize = 50; }

// Flag-setting execution ports (u1, u2, u3 = FireUnitI0, FireUnitI1, FireUnitI2)
def FireUnitFlg : ProcResource<3> { let BufferSize = 66; }

// 4 FP/Vector Schedulers (each 36 entries)
def FireUnitFP0 : ProcResource<1> { let BufferSize = 36; } // u14 (special FP pipe)
def FireUnitFP1 : ProcResource<1> { let BufferSize = 36; }
def FireUnitFP2 : ProcResource<1> { let BufferSize = 36; }
def FireUnitFP3 : ProcResource<1> { let BufferSize = 36; }
def FireUnitFP  : ProcResource<4> { let BufferSize = 144; }

// FCSEL execution ports (u13, u14)
def FireUnitFPSel : ProcResource<2> { let BufferSize = 72; }

// 1 MEM Scheduler (28 entries)
def FireUnitMem : ProcResource<4> { let BufferSize = 28; } // u7-u10: Store x2, Load x3

def FireLoadBuffer  : ProcResource<3> { let BufferSize = 130; } // 3 loads per cycle
def FireStoreBuffer : ProcResource<2> { let BufferSize = 60; }  // 2 stores per cycle

//===----------------------------------------------------------------------===//
// Target-wide SchedWrites mappings for Firestorm Model

let SchedModel = FirestormModel in {

def : WriteRes<WriteImm, []> { let Latency = 0; }
def : WriteRes<WriteI, [FireUnitI]> { let Latency = 1; }
def : WriteRes<WriteISReg, [FireUnitI]> { let Latency = 2; let ReleaseAtCycles = [2]; }
def : WriteRes<WriteIEReg, [FireUnitI]> { let Latency = 2; let ReleaseAtCycles = [2]; }
def : WriteRes<WriteExtr, [FireUnitI, FireUnitIMul, FireUnitI5]> { let Latency = 1; }
def : WriteRes<WriteIS, [FireUnitI]> { let Latency = 1; }
def : WriteRes<WriteIM32, [FireUnitI, FireUnitIMul]> { let Latency = 3; }
def : WriteRes<WriteIM64, [FireUnitI, FireUnitIMul]> { let Latency = 3; }
// Fast input class for SDIV/UDIV. Integer issues and divider occupancy differ.
def : WriteRes<WriteID32, [FireUnitI, FireUnitI4]> { let Latency = 7; let ReleaseAtCycles = [1, 2]; }
def : WriteRes<WriteID64, [FireUnitI, FireUnitI4]> { let Latency = 7; let ReleaseAtCycles = [1, 2]; }
def : WriteRes<WriteBr, [FireUnitI, FireUnitFlg, FireUnitBranch]> { let Latency = 1; }
def : WriteRes<WriteBrReg, [FireUnitI, FireUnitFlg, FireUnitBranch, FireUnitI1]> { let Latency = 1; }
def : WriteRes<WriteLD, [FireUnitMem, FireLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteST, [FireUnitMem, FireStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteSTP, [FireUnitMem, FireStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteAdr, [FireUnitI]> { let Latency = 1; }
def : WriteRes<WriteLDIdx, [FireUnitMem, FireLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteSTIdx, [FireUnitMem, FireStoreBuffer]> { let Latency = 1; }

def : WriteRes<WriteLDHi, [FireUnitMem, FireLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteSys, [FireUnitI0]> { let Latency = 10; }
def : WriteRes<WriteBarrier, [FireUnitMem]> { let Latency = 10; }
def : WriteRes<WriteHint, [FireUnitI0]> { let Latency = 1; }

def : WriteRes<WriteF, [FireUnitFP]> { let Latency = 3; }
def : WriteRes<WriteFCmp, [FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 2; }
def : WriteRes<WriteFCvt, [FireUnitFP]> { let Latency = 4; } // Worst-case FP convert (3-4c)
def : WriteRes<WriteFCopy, [FireUnitFP]> { let Latency = 1; }
def : WriteRes<WriteFImm, [FireUnitFP]> { let Latency = 1; }
def : WriteRes<WriteFMul, [FireUnitFP]> { let Latency = 4; } // Worst-case FP multiply / FMA (4c)
// FP divide / square root: one latency per form, from Dougall Johnson's Firestorm
// tables (https://dougallj.github.io/applecpu/firestorm-simd.html).  WriteFDiv is
// only the fallback for a form with no row below.
def : WriteRes<WriteFDiv, [FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 13; }
// One FP issue per operation. The special pipe can remain busy longer.
def FireDivSqrt7cTP1 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 7; let ReleaseAtCycles = [1, 1, 1]; }
def : InstRW<[FireDivSqrt7cTP1], (instrs FDIVHrr, FDIVv4f16, FDIVv8f16)>;
def FireDivSqrt8cTP1 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 8; let ReleaseAtCycles = [1, 1, 1]; }
def : InstRW<[FireDivSqrt8cTP1], (instrs FDIVSrr, FDIVv2f32, FDIVv4f32)>;
def FireDivSqrt10cTP1 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 10; let ReleaseAtCycles = [1, 1, 1]; }
def : InstRW<[FireDivSqrt10cTP1], (instrs FDIVDrr, FDIVv2f64)>;
def FireDivSqrt8cTP2 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 8; let ReleaseAtCycles = [1, 1, 2]; }
def : InstRW<[FireDivSqrt8cTP2], (instrs FSQRTHr, FSQRTv4f16, FSQRTv8f16)>;
def FireDivSqrt10cTP2 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 10; let ReleaseAtCycles = [1, 1, 2]; }
def : InstRW<[FireDivSqrt10cTP2], (instrs FSQRTSr, FSQRTv2f32, FSQRTv4f32)>;
def FireDivSqrt13cTP2 : SchedWriteRes<[FireUnitFP, FireUnitFPSel, FireUnitFP0]> { let Latency = 13; let ReleaseAtCycles = [1, 1, 2]; }
def : InstRW<[FireDivSqrt13cTP2], (instrs FSQRTDr, FSQRTv2f64)>;



def : WriteRes<WriteVd, [FireUnitFP]> { let Latency = 2; }
def : WriteRes<WriteVq, [FireUnitFP]> { let Latency = 2; }
def : WriteRes<WriteVLD, [FireUnitMem, FireLoadBuffer]> { let Latency = 3; }
def : WriteRes<WriteVST, [FireUnitMem, FireStoreBuffer]> { let Latency = 1; }

def : WriteRes<WriteAtomic, []> { let Unsupported = 1; }

// Zero-cycle execution (Zero-latency, no ProcResource consumed) for Register Renaming elimination (Hardware Copy-on-Write)
def WriteZeroFire : SchedWriteRes<[]> { let Latency = 0; }

// InstRW overrides for Firestorm Processor Model:
// 1. Zero-cycle Register Renaming Elimination (immediate MOV aliases, NOP)
def : InstRW<[WriteZeroFire], (instrs MOVZWi, MOVZXi, MOVNWi, MOVNXi, NOP)>;
// 2. PC-relative Address Calculation (u1, u2)
def : InstRW<[WriteAdr], (instrs ADR, ADRP)>;
// 4. Scalar Stores (u7-u8) - 1 cycle latency
def : InstRW<[WriteST], (instrs STRBui, STRHui, STRWui, STRXui, STRBroX, STRHroX, STRWroX, STRXroX, STPWi, STPXi)>;
// 5. Vector floating-point multiply / multiply-accumulate, and add/sub.
// AArch64 gives the SIMD FP data-processing instructions Sched<[WriteVq]> /
// Sched<[WriteVd]>, i.e. the generic 2c vector-ALU write, NOT WriteFMul /
// WriteF.  Without these two rules every vector FP op on Firestorm simulated
// at 2c: sched class #809 (FMLAv2f64_FMLSv2f64) resolved to latency 2 here
// while Icestorm gave it 4, #1640 (FMULv2f64) 2 vs 4, #1619 (FADDv2f64) 2 vs 3.
// Icestorm already carries the equivalent overrides (AArch64SchedIcestorm.td
// rules 7-8); Firestorm was simply missing them, so the P-core - the one that
// actually runs vectorised floating-point code - was the less faithful of the two.
// Dougall Johnson's firestorm-simd.html gives, for EVERY element size and for
// both the vector and by-element forms:
//   FMUL / FNMUL / FMLA / FMLS   4c, throughput 0.25 (u11-14)
//   FADD / FSUB                  3c, throughput 0.25 (u11-14)
// (icestorm-simd.html: identical latencies, throughput 0.5.)  So FMUL-family
// -> WriteFMul (4c) and FADD/FSUB -> WriteF (3c) reproduce the source exactly.
// The SCALAR forms (FMULDrr, FMADDDrrr, ...) already resolve correctly through
// their own Sched<[WriteFMul]>; these rules fix the vector / by-element forms.
// Kept as a source-fidelity fix and for symmetry with Icestorm.
def : InstRW<[WriteFMul], (instregex "^F(MUL|MLA|MLS|NMUL|NMLA|NMLS)[v_].*")>;
def : InstRW<[WriteF], (instregex "^F(ADD|SUB)v.*")>;
// 6. Scalar FP move, abs/neg, min/max, select, compare and convert (firestorm-simd.html):
//   FMOV (register), FABS, FNEG, scalar FMAX/FMIN/FMAXNM/FMINNM        2c, TP 0.25 (u11-14)
//   FCSEL                                                              2c, TP 0.5 (u13/14)
//   FABD; FCVT, FCVTL/N/XN, FCVT[AMNPZ][SU] and [SU]CVTF that stay in the
//   FP/SIMD register file (scalar and vector)                         3c, TP 0.25 (u11-14)
//   FCMP / FCMPE / FCCMP / FCCMPE                                      2c, TP 1 (u14, WriteFCmp)
//   FCVT[AMNPZ][SU] to a GPR: TP 0.5, 2 uops with 2 FP issues, so the write
//   occupies the FP pipes for 2 cycles.  The page gives the latency only as an
//   upper bound ("<=13"), so the 4c of WriteFCvt is kept.
// FMOV (register) is not eliminated: firestorm.html eliminates only full-width
// vector register moves (mov v0.16b, v1.16b), not v0.8b or scalar FP moves.
def FireWriteF_2c : SchedWriteRes<[FireUnitFP]> { let Latency = 2; }
def FireWriteF_3c : SchedWriteRes<[FireUnitFP]> { let Latency = 3; }
def FireWriteFCSel : SchedWriteRes<[FireUnitFP, FireUnitFPSel]> { let Latency = 2; }
def FireWriteFCvtToGPR : SchedWriteRes<[FireUnitFP]> { let Latency = 4; let NumMicroOps = 2; let ReleaseAtCycles = [2]; }
def : InstRW<[FireWriteF_2c], (instrs
    FMOVDr, FMOVHr, FMOVSr, FABSDr, FABSHr, FABSSr, FNEGDr, FNEGHr, FNEGSr, FABSv2f32, FABSv2f64,
    FABSv4f16, FABSv4f32, FABSv8f16, FNEGv2f32, FNEGv2f64, FNEGv4f16, FNEGv4f32, FNEGv8f16, FMAXDrr,
    FMAXHrr, FMAXNMDrr, FMAXNMHrr, FMAXNMSrr, FMAXSrr, FMINDrr, FMINHrr, FMINNMDrr, FMINNMHrr,
    FMINNMSrr, FMINSrr)>;
def : InstRW<[FireWriteFCSel], (instrs FCSELDrrr, FCSELHrrr, FCSELSrrr)>;
def : InstRW<[FireWriteF_3c], (instrs
    FABD16, FABD32, FABD64, FABDv2f32, FABDv2f64, FABDv4f16, FABDv4f32, FABDv8f16, FCVTASDHr,
    FCVTASDSr, FCVTASSDr, FCVTASSHr, FCVTASv1f16, FCVTASv1i32, FCVTASv1i64, FCVTASv2f32,
    FCVTASv2f64, FCVTASv4f16, FCVTASv4f32, FCVTASv8f16, FCVTAUDHr, FCVTAUDSr, FCVTAUSDr, FCVTAUSHr,
    FCVTAUv1f16, FCVTAUv1i32, FCVTAUv1i64, FCVTAUv2f32, FCVTAUv2f64, FCVTAUv4f16, FCVTAUv4f32,
    FCVTAUv8f16, FCVTDHr, FCVTDSr, FCVTHDr, FCVTHSr, FCVTLv2i32, FCVTLv4i16, FCVTLv4i32, FCVTLv8i16,
    FCVTMSDHr, FCVTMSDSr, FCVTMSSDr, FCVTMSSHr, FCVTMSv1f16, FCVTMSv1i32, FCVTMSv1i64, FCVTMSv2f32,
    FCVTMSv2f64, FCVTMSv4f16, FCVTMSv4f32, FCVTMSv8f16, FCVTMUDHr, FCVTMUDSr, FCVTMUSDr, FCVTMUSHr,
    FCVTMUv1f16, FCVTMUv1i32, FCVTMUv1i64, FCVTMUv2f32, FCVTMUv2f64, FCVTMUv4f16, FCVTMUv4f32,
    FCVTMUv8f16, FCVTNSDHr, FCVTNSDSr, FCVTNSSDr, FCVTNSSHr, FCVTNSv1f16, FCVTNSv1i32, FCVTNSv1i64,
    FCVTNSv2f32, FCVTNSv2f64, FCVTNSv4f16, FCVTNSv4f32, FCVTNSv8f16, FCVTNUDHr, FCVTNUDSr,
    FCVTNUSDr, FCVTNUSHr, FCVTNUv1f16, FCVTNUv1i32, FCVTNUv1i64, FCVTNUv2f32, FCVTNUv2f64,
    FCVTNUv4f16, FCVTNUv4f32, FCVTNUv8f16, FCVTNv2i32, FCVTNv4i16, FCVTNv4i32, FCVTNv8i16,
    FCVTPSDHr, FCVTPSDSr, FCVTPSSDr, FCVTPSSHr, FCVTPSv1f16, FCVTPSv1i32, FCVTPSv1i64, FCVTPSv2f32,
    FCVTPSv2f64, FCVTPSv4f16, FCVTPSv4f32, FCVTPSv8f16, FCVTPUDHr, FCVTPUDSr, FCVTPUSDr, FCVTPUSHr,
    FCVTPUv1f16, FCVTPUv1i32, FCVTPUv1i64, FCVTPUv2f32, FCVTPUv2f64, FCVTPUv4f16, FCVTPUv4f32,
    FCVTPUv8f16, FCVTSDr, FCVTSHr, FCVTXNv1i64, FCVTXNv2f32, FCVTXNv4f32, FCVTZSDHr, FCVTZSDSr,
    FCVTZSSDr, FCVTZSSHr, FCVTZSd, FCVTZSh, FCVTZSs, FCVTZSv1f16, FCVTZSv1i32, FCVTZSv1i64,
    FCVTZSv2f32, FCVTZSv2f64, FCVTZSv2i32_shift, FCVTZSv2i64_shift, FCVTZSv4f16, FCVTZSv4f32,
    FCVTZSv4i16_shift, FCVTZSv4i32_shift, FCVTZSv8f16, FCVTZSv8i16_shift, FCVTZUDHr, FCVTZUDSr,
    FCVTZUSDr, FCVTZUSHr, FCVTZUd, FCVTZUh, FCVTZUs, FCVTZUv1f16, FCVTZUv1i32, FCVTZUv1i64,
    FCVTZUv2f32, FCVTZUv2f64, FCVTZUv2i32_shift, FCVTZUv2i64_shift, FCVTZUv4f16, FCVTZUv4f32,
    FCVTZUv4i16_shift, FCVTZUv4i32_shift, FCVTZUv8f16, FCVTZUv8i16_shift, SCVTFDSr, SCVTFHDr,
    SCVTFHSr, SCVTFSDr, SCVTFd, SCVTFh, SCVTFs, SCVTFv1i16, SCVTFv1i32, SCVTFv1i64, SCVTFv2f32,
    SCVTFv2f64, SCVTFv2i32_shift, SCVTFv2i64_shift, SCVTFv4f16, SCVTFv4f32, SCVTFv4i16_shift,
    SCVTFv4i32_shift, SCVTFv8f16, SCVTFv8i16_shift, UCVTFDSr, UCVTFHDr, UCVTFHSr, UCVTFSDr, UCVTFd,
    UCVTFh, UCVTFs, UCVTFv1i16, UCVTFv1i32, UCVTFv1i64, UCVTFv2f32, UCVTFv2f64, UCVTFv2i32_shift,
    UCVTFv2i64_shift, UCVTFv4f16, UCVTFv4f32, UCVTFv4i16_shift, UCVTFv4i32_shift, UCVTFv8f16,
    UCVTFv8i16_shift)>;
def : InstRW<[FireWriteFCvtToGPR], (instrs
    FCVTASUWDr, FCVTASUWHr, FCVTASUWSr, FCVTASUXDr, FCVTASUXHr, FCVTASUXSr, FCVTAUUWDr, FCVTAUUWHr,
    FCVTAUUWSr, FCVTAUUXDr, FCVTAUUXHr, FCVTAUUXSr, FCVTMSUWDr, FCVTMSUWHr, FCVTMSUWSr, FCVTMSUXDr,
    FCVTMSUXHr, FCVTMSUXSr, FCVTMUUWDr, FCVTMUUWHr, FCVTMUUWSr, FCVTMUUXDr, FCVTMUUXHr, FCVTMUUXSr,
    FCVTNSUWDr, FCVTNSUWHr, FCVTNSUWSr, FCVTNSUXDr, FCVTNSUXHr, FCVTNSUXSr, FCVTNUUWDr, FCVTNUUWHr,
    FCVTNUUWSr, FCVTNUUXDr, FCVTNUUXHr, FCVTNUUXSr, FCVTPSUWDr, FCVTPSUWHr, FCVTPSUWSr, FCVTPSUXDr,
    FCVTPSUXHr, FCVTPSUXSr, FCVTPUUWDr, FCVTPUUWHr, FCVTPUUWSr, FCVTPUUXDr, FCVTPUUXHr, FCVTPUUXSr,
    FCVTZSSWDri, FCVTZSSWHri, FCVTZSSWSri, FCVTZSSXDri, FCVTZSSXHri, FCVTZSSXSri, FCVTZSUWDr,
    FCVTZSUWHr, FCVTZSUWSr, FCVTZSUXDr, FCVTZSUXHr, FCVTZSUXSr, FCVTZUSWDri, FCVTZUSWHri,
    FCVTZUSWSri, FCVTZUSXDri, FCVTZUSXHri, FCVTZUSXSri, FCVTZUUWDr, FCVTZUUWHr, FCVTZUUWSr,
    FCVTZUUXDr, FCVTZUUXHr, FCVTZUUXSr)>;
// 7. MOVK: 1c, TP 0.167 (u1-6).  It is not eliminated: firestorm.html eliminates
// the immediate "mov" aliases (movz/movn/bitwise), and lists mov + movk as not fused.
def : InstRW<[WriteI], (instrs MOVKWi, MOVKXi)>;
// 8. Flag-setting ALU operations and conditional select / compare: 1c, TP 0.333,
// u1-3 only (firestorm-int.html: ADDS/SUBS/CMP (immediate), TST (immediate),
// CCMP/CCMN, CSEL/CSINC/CSINV/CSNEG and their aliases).  The register and
// shifted-register forms are handled by the variants below.
def FireWriteFlg : SchedWriteRes<[FireUnitI, FireUnitFlg]> { let Latency = 1; }
def : InstRW<[FireWriteFlg], (instrs
    ADDSWri, ADDSXri, ANDSWri, ANDSXri, SUBSWri, SUBSXri, CCMNWi, CCMNWr, CCMNXi, CCMNXr, CCMPWi,
    CCMPWr, CCMPXi, CCMPXr, CSELWr, CSELXr, CSINCWr, CSINCXr, CSINVWr, CSINVXr, CSNEGWr, CSNEGXr)>;


// Register ALU forms share opcodes with their shifted forms. A shift
// consumes a second integer issue but still counts as one pipeline uop.
def FireCopyX : MCSchedPredicate<CheckAll<[CheckIsReg1Zero, CheckNot<CheckIsReg2Zero>, CheckImmOperand<3, 0>]>>;
def FireRegALU : SchedWriteVariant<[
    SchedVar<RegShiftedPred, [WriteISReg]>, SchedVar<NoSchedPred, [WriteI]>]>;
def FireOrrX : SchedWriteVariant<[
    SchedVar<FireCopyX, [WriteZeroFire]>,
    SchedVar<RegShiftedPred, [WriteISReg]>, SchedVar<NoSchedPred, [WriteI]>]>;
def : InstRW<[FireRegALU], (instregex "^(ADD|SUB|AND|BIC|EOR|EON|ORN)[WX]rs$")>;
def : InstRW<[FireRegALU], (instrs ORRWrs)>;
def : InstRW<[FireOrrX], (instrs ORRXrs)>;

def FireShiftFlg : SchedWriteRes<[FireUnitI, FireUnitFlg]> {
  let Latency = 2; let ReleaseAtCycles = [2, 2];
}
def FireRegFlg : SchedWriteVariant<[
    SchedVar<RegShiftedPred, [FireShiftFlg]>, SchedVar<NoSchedPred, [FireWriteFlg]>]>;
def : InstRW<[FireRegFlg], (instregex "^(ADDS|SUBS|ANDS|BICS)[WX]rs$")>;
def : InstRW<[FireShiftFlg], (instregex "^(ADDS|SUBS)[WX]rx(64)?$")>;

// MUL can use u5 or u6. An actual accumulate requires u6.
def FireMAC : SchedWriteRes<[FireUnitI, FireUnitIMul, FireUnitI5]> { let Latency = 3; }
def FireMulOrMAC : SchedWriteVariant<[
    SchedVar<IsReg3ZeroPred, [WriteIM64]>, SchedVar<NoSchedPred, [FireMAC]>]>;
def : InstRW<[FireMulOrMAC, ReadIM, ReadIM, ReadIMA],
             (instrs MADDWrrr, MADDXrrr, MSUBWrrr, MSUBXrrr)>;

// Attach the bypass only to a load base. LoadUI has no read in LLVM.
// A GPR pair writes two results with one memory issue. Only the first
// result can bypass to the base of the next load.
def FireLoadBase : SchedReadAdvance<1, [WriteLD, WriteLDIdx]>;
def FirePairHi : SchedWriteRes<[]> { let Latency = 4; }
def : InstRW<[WriteLD, FireLoadBase], (instregex "^LDR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)(ui|ro[WX])$")>;
def : InstRW<[WriteAdr, WriteLD, FireLoadBase], (instregex "^LDR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)(pre|post)$")>;
def : InstRW<[WriteLD, FireLoadBase], (instregex "^LDUR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)i$")>;
def : InstRW<[WriteLD, FirePairHi, FireLoadBase], (instrs LDPWi, LDPXi)>;
def : InstRW<[WriteAdr, WriteLD, FirePairHi, FireLoadBase],
             (instrs LDPWpre, LDPWpost, LDPXpre, LDPXpost)>;

// Each Q register consumes a separate 128-bit transfer. Indexed Q pairs
// update the address with an extra issue within the same two uops.
def FirePairUpdate : SchedWriteRes<[FireUnitI]> { let Latency = 1; let NumMicroOps = 0; }
def : InstRW<[WriteLD, WriteLD], (instrs LDPQi)>;
def : InstRW<[FirePairUpdate, WriteLD, WriteLD], (instrs LDPQpre, LDPQpost)>;
def : InstRW<[WriteST, WriteST], (instrs STPQi)>;
def : InstRW<[FirePairUpdate, WriteST, WriteST], (instrs STPQpre, STPQpost)>;

def : ReadAdvance<ReadI, 0>;
def : ReadAdvance<ReadISReg, 0>;
def : ReadAdvance<ReadIEReg, 0>;
def : ReadAdvance<ReadIM, 0>;
// MADD / MSUB accumulator (addend) forwarding.  Dougall Johnson's
// "Complex Latencies" note, identical on firestorm.html and icestorm.html:
// "MADD's output can be passed to its third operand (the addend) with 1c
// latency, but if it's chained with other instructions it has 3c latency."
// AArch64 gives MADD/MSUB Sched<[WriteIM32/64, ReadIM, ReadIM, ReadIMA]>, so
// the addend is exactly the ReadIMA slot and the 1c figure is expressible as
// a 2-cycle ReadAdvance off the 3c WriteIM32/WriteIM64 latency -- RESTRICTED
// to a multiply producer, because the quoted 1c applies only when a MADD
// feeds a MADD's addend; anything else chained off MADD still sees 3c.
def : ReadAdvance<ReadIMA, 2, [WriteIM32, WriteIM64, FireMAC]>;
def : ReadAdvance<ReadID, 0>;
def : ReadAdvance<ReadST, 0>;
def : ReadAdvance<ReadExtrHi, 0>;
def : ReadAdvance<ReadAdrBase, 0>;
def : ReadAdvance<ReadVLD, 0>;

} // SchedModel = FirestormModel
