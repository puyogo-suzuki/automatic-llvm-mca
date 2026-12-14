//=- AArch64SchedIcestorm.td - Apple Icestorm Scheduling Definitions -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the machine model for Apple Icestorm (M1 E-Core).
//
// Reference & Source Attribution:
//   Apple Microarchitecture Research by Dougall Johnson
//   https://dougallj.github.io/applecpu/icestorm.html
//   https://dougallj.github.io/applecpu/icestorm-int.html
//   https://dougallj.github.io/applecpu/icestorm-simd.html
//
//===----------------------------------------------------------------------===//

def IcestormModel : SchedMachineModel {
  let IssueWidth = 4;           // 4 uops per cycle
  let MicroOpBufferSize = 60;   // Coalesced Retire Queue (ROB) = 60 entries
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
// Processor Resources & Units (Ports) on IceStorm
//
// Integer units (3 units):
//   u1: alu + br + mrs
//   u2: alu + br + div + ptrauth
//   u3: alu + mul + bfm + crc
//
// Load & Store units (2 units):
//   u4: load/store + amx
//   u5: load
//
// FP / SIMD units (2 units):
//   u6: fp/simd
//   u7: fp/simd + fdiv + to-int + div + recp + sqrt + sha + jcvtzs
//===----------------------------------------------------------------------===//

def IceUnitI0 : ProcResource<1> { let BufferSize = 9; } // u1
def IceUnitI1 : ProcResource<1> { let BufferSize = 9; } // u2
def IceUnitI2 : ProcResource<1> { let BufferSize = 9; } // u3
def IceUnitI  : ProcResource<3> { let BufferSize = 27; }

def IceBranch  : ProcResource<2> { let BufferSize = 18; } // u1/u2

def IceUnitFP0 : ProcResource<1> { let BufferSize = 13; } // u6
def IceUnitFP1 : ProcResource<1> { let BufferSize = 13; } // u7
def IceUnitFP  : ProcResource<2> { let BufferSize = 26; }  // Dual 128-bit FP/SIMD pipes

def IceUnitMem     : ProcResource<2> { let BufferSize = 24; } // Dual memory units (u4, u5)
def IceLoadBuffer  : ProcResource<2> { let BufferSize = 30; } // 2 loads/cyc (128-bit loads supported)
def IceStoreBuffer : ProcResource<1> { let BufferSize = 18; } // 1 store/cyc

//===----------------------------------------------------------------------===//
// Target-wide SchedWrites mappings for Icestorm Model
//===----------------------------------------------------------------------===//

let SchedModel = IcestormModel in {

// 1. Basic Integer Writes
def : WriteRes<WriteImm, []> { let Latency = 0; }
def : WriteRes<WriteI, [IceUnitI]> { let Latency = 1; }
def : WriteRes<WriteISReg, [IceUnitI]> { let Latency = 2; let ReleaseAtCycles = [2]; }
def : WriteRes<WriteIEReg, [IceUnitI]> { let Latency = 2; let ReleaseAtCycles = [2]; }
def : WriteRes<WriteExtr, [IceUnitI, IceUnitI2]> { let Latency = 1; }
def : WriteRes<WriteIS, [IceUnitI]> { let Latency = 1; }
def : WriteRes<WriteIM32, [IceUnitI, IceUnitI2]> { let Latency = 3; }
def : WriteRes<WriteIM64, [IceUnitI, IceUnitI2]> { let Latency = 3; }
// Fast input class for SDIV/UDIV. Integer issues and divider occupancy differ.
def : WriteRes<WriteID32, [IceUnitI, IceUnitI1]> { let Latency = 7; let ReleaseAtCycles = [2, 7]; }
def : WriteRes<WriteID64, [IceUnitI, IceUnitI1]> { let Latency = 7; let ReleaseAtCycles = [2, 7]; }
def : WriteRes<WriteBr, [IceUnitI, IceBranch]> { let Latency = 1; }
def : WriteRes<WriteBrReg, [IceUnitI, IceBranch, IceUnitI0]> { let Latency = 1; }
def : WriteRes<WriteLD, [IceUnitMem, IceLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteST, [IceUnitMem, IceStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteSTP, [IceUnitMem, IceStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteAdr, [IceUnitI]> { let Latency = 1; }
def : WriteRes<WriteLDIdx, [IceUnitMem, IceLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteSTIdx, [IceUnitMem, IceStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteLDHi, [IceUnitMem, IceLoadBuffer]> { let Latency = 4; }
def : WriteRes<WriteSys, [IceUnitI0]> { let Latency = 10; }
def : WriteRes<WriteBarrier, [IceUnitMem]> { let Latency = 10; }
def : WriteRes<WriteHint, [IceUnitI0]> { let Latency = 1; }

// 2. Floating Point & SIMD Writes (Dual 128-bit pipelines, using worst-case measured latencies)
def : WriteRes<WriteF, [IceUnitFP]> { let Latency = 3; }
def : WriteRes<WriteFCmp, [IceUnitFP, IceUnitFP1]> { let Latency = 2; }
def : WriteRes<WriteFCvt, [IceUnitFP]> { let Latency = 4; } // Worst-case FP convert (3-4c)
def : WriteRes<WriteFCopy, [IceUnitFP]> { let Latency = 1; }
def : WriteRes<WriteFImm, [IceUnitFP]> { let Latency = 1; }
def : WriteRes<WriteFMul, [IceUnitFP]> { let Latency = 4; } // Worst-case FP multiply / FMA (3-4c)
// FP divide / square root: one latency per form, from Dougall Johnson's Icestorm
// tables (https://dougallj.github.io/applecpu/icestorm-simd.html).  WriteFDiv is
// only the fallback for a form with no row below.
def : WriteRes<WriteFDiv, [IceUnitFP, IceUnitFP1]> { let Latency = 17; }

def : WriteRes<WriteVd, [IceUnitFP]> { let Latency = 2; }
def : WriteRes<WriteVq, [IceUnitFP]> { let Latency = 2; }
def : WriteRes<WriteVLD, [IceUnitMem, IceLoadBuffer]> { let Latency = 3; }
def : WriteRes<WriteVST, [IceUnitMem, IceStoreBuffer]> { let Latency = 1; }
def : WriteRes<WriteAtomic, []> { let Unsupported = 1; }

// Zero-cycle execution (Zero-latency, Register Renaming Elimination)
def WriteZeroIce : SchedWriteRes<[]> { let Latency = 0; }

//===----------------------------------------------------------------------===//
// Instruction-Specific Overrides (InstRW) for IceStorm (Dougall Johnson Research)
//===----------------------------------------------------------------------===//

// 1. Zero-cycle Elimination (0 latency, no execution resource)
def : InstRW<[WriteZeroIce], (instrs MOVZWi, MOVZXi, MOVNWi, MOVNXi, NOP, ADR, ADRP)>;
def : InstRW<[WriteI], (instrs MOVKWi, MOVKXi)>;

// 2. Scalar Loads & Stores (4c general load, 3c load-to-load base forwarding / 1c store)
def : InstRW<[WriteLD], (instregex "^LDR[BHSDQ]?(ui|l|ro[WX])?$")>;
def : InstRW<[WriteST], (instregex "^STR[BHSDQ]?(ui|ro[WX])?$")>;
def : InstRW<[WriteST], (instregex "^STP[WXSD]i$")>;

// 3. Vector Loads & Stores (128-bit & 64-bit SIMD - 3c load / 1c store, TP=0.5 on Dual IceLoadBuffer)
def : InstRW<[WriteVLD], (instregex "^LD[1234](One|Two|Three|Four)?v.*")>;
def : InstRW<[WriteVLD], (instregex "^LD[1234]r?_.*")>;
def : InstRW<[WriteVST], (instregex "^ST[1234](One|Two|Three|Four)?v.*")>;
def : InstRW<[WriteVST], (instregex "^ST[1234]r?_.*")>;

// 4. Vector Integer Arithmetic, Logic, Negation & Absolute Value (Latency=2c, TP=0.5 on Dual IceUnitFP)
def : InstRW<[WriteVd], (instregex "^(ADD|SUB|AND|BIC|ORR|EOR|ORN|NOT|NEG|ABS)v.*")>;
def : InstRW<[WriteVd], (instregex "^(ADDHN|SUBHN|RADDHN|RSUBHN)v.*")>;

// 5. Vector Min / Max Operations (Latency=2c, TP=0.5 on Dual IceUnitFP)
def : InstRW<[WriteVd], (instregex "^[SU]?(MAX|MIN)P?v.*")>;
def : InstRW<[WriteVd], (instregex "^F(MAX|MIN)P?N?M?v.*")>;

// 6. Vector Shifts (Latency=2c, TP=0.5 on Dual IceUnitFP)
def : InstRW<[WriteVd], (instregex "^[SU]?(SHL|SHRN|SHLL|SHR|SRA)v.*")>;

// 7. Vector Multiply & Multiply-Accumulate (Latency=3-4c, TP=0.5 on Dual IceUnitFP)
def : InstRW<[WriteFMul], (instregex "^(MUL|MLA|MLS|SQDMULH|SQRDMLAH|SQRDMLSH)[v_].*")>;
def : InstRW<[WriteFMul], (instregex "^F(MUL|MLA|MLS|NMUL|NMLA|NMLS)[v_].*")>;

// 8. Floating Point Add/Sub (Latency=3c, TP=0.5 on Dual IceUnitFP).  FP compare,
// convert, move, abs/neg, min/max and select are in section 11.
def : InstRW<[WriteF], (instregex "^F(ADD|SUB)v.*")>;

// 9. Floating Point Divide & Square Root (Latency=10-15c on IceUnitFP1)
// One FP issue per operation. The special pipe can remain busy longer.
def IceDivSqrt7cTP1 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 7; let ReleaseAtCycles = [1, 1]; }
def : InstRW<[IceDivSqrt7cTP1], (instrs FDIVHrr, FDIVv4f16)>;
def IceDivSqrt8cTP1 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 8; let ReleaseAtCycles = [1, 1]; }
def : InstRW<[IceDivSqrt8cTP1], (instrs FDIVSrr, FDIVv2f32)>;
def IceDivSqrt10cTP1 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 10; let ReleaseAtCycles = [1, 1]; }
def : InstRW<[IceDivSqrt10cTP1], (instrs FDIVDrr)>;
def IceDivSqrt8cTP2 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 8; let ReleaseAtCycles = [1, 2]; }
def : InstRW<[IceDivSqrt8cTP2], (instrs FDIVv8f16, FSQRTHr, FSQRTv4f16)>;
def IceDivSqrt9cTP2 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 9; let ReleaseAtCycles = [1, 2]; }
def : InstRW<[IceDivSqrt9cTP2], (instrs FDIVv4f32)>;
def IceDivSqrt11cTP2 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 11; let ReleaseAtCycles = [1, 2]; }
def : InstRW<[IceDivSqrt11cTP2], (instrs FDIVv2f64)>;
def IceDivSqrt10cTP2 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 10; let ReleaseAtCycles = [1, 2]; }
def : InstRW<[IceDivSqrt10cTP2], (instrs FSQRTSr, FSQRTv2f32)>;
def IceDivSqrt13cTP2 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 13; let ReleaseAtCycles = [1, 2]; }
def : InstRW<[IceDivSqrt13cTP2], (instrs FSQRTDr)>;
def IceDivSqrt10cTP4 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 10; let ReleaseAtCycles = [1, 4]; }
def : InstRW<[IceDivSqrt10cTP4], (instrs FSQRTv8f16)>;
def IceDivSqrt12cTP4 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 12; let ReleaseAtCycles = [1, 4]; }
def : InstRW<[IceDivSqrt12cTP4], (instrs FSQRTv4f32)>;
def IceDivSqrt15cTP4 : SchedWriteRes<[IceUnitFP, IceUnitFP1]> { let Latency = 15; let ReleaseAtCycles = [1, 4]; }
def : InstRW<[IceDivSqrt15cTP4], (instrs FSQRTv2f64)>;


// 10. Vector Permute, Extract, Table & Duplicate (Latency=2c, TP=0.5 on Dual IceUnitFP)
def : InstRW<[WriteVd], (instregex "^(EXT|TBL|TBX|DUP|INS|UMOV|SMOV|REV|UZP|TRN|ZIP)[12]?v.*")>;

// 11. Scalar FP move, abs/neg, min/max, select, compare and convert (icestorm-simd.html):
//   FMOV (register), FABS, FNEG, scalar FMAX/FMIN/FMAXNM/FMINNM, FCSEL   2c, TP 0.5 (u6-7)
//   FABD; FCVT, FCVTL/N/XN, FCVT[AMNPZ][SU] and [SU]CVTF that stay in the
//   FP/SIMD register file (scalar and vector)                         3c, TP 0.5 (u6-7)
//   FCMP / FCMPE / FCCMP / FCCMPE                                      2c, TP 1 (WriteFCmp)
//   FCVT[AMNPZ][SU] to a GPR: TP 1, 2 uops with 2 FP issues, so the write
//   occupies the FP pipes for 2 cycles.  The page gives the latency only as an
//   upper bound ("<=10"), so the 4c of WriteFCvt is kept.
//   [SU]CVTF from a GPR: latency also only "<=10", TP 0.5; WriteFCvt is kept.
// FMOV (register) is not eliminated on Icestorm: the page's elimination list
// (movz + movk, adr/adrp, and Firestorm's list, where only full-width vector
// moves are eliminated) does not include it.
def IceWriteF_2c : SchedWriteRes<[IceUnitFP]> { let Latency = 2; }
def IceWriteF_3c : SchedWriteRes<[IceUnitFP]> { let Latency = 3; }
def IceWriteFCvtToGPR : SchedWriteRes<[IceUnitFP]> { let Latency = 4; let NumMicroOps = 2; let ReleaseAtCycles = [2]; }
def : InstRW<[IceWriteF_2c], (instrs
    FMOVDr, FMOVHr, FMOVSr, FABSDr, FABSHr, FABSSr, FNEGDr, FNEGHr, FNEGSr, FABSv2f32, FABSv2f64,
    FABSv4f16, FABSv4f32, FABSv8f16, FNEGv2f32, FNEGv2f64, FNEGv4f16, FNEGv4f32, FNEGv8f16, FMAXDrr,
    FMAXHrr, FMAXNMDrr, FMAXNMHrr, FMAXNMSrr, FMAXSrr, FMINDrr, FMINHrr, FMINNMDrr, FMINNMHrr,
    FMINNMSrr, FMINSrr)>;
def : InstRW<[IceWriteF_2c], (instrs FCSELDrrr, FCSELHrrr, FCSELSrrr)>;
def : InstRW<[IceWriteF_3c], (instrs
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
def : InstRW<[IceWriteFCvtToGPR], (instrs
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
def : InstRW<[WriteFCmp], (instrs
    FCCMPDrr, FCCMPEDrr, FCCMPEHrr, FCCMPESrr, FCCMPHrr, FCCMPSrr, FCMPDri, FCMPDrr, FCMPEDri,
    FCMPEDrr, FCMPEHri, FCMPEHrr, FCMPESri, FCMPESrr, FCMPHri, FCMPHrr, FCMPSri, FCMPSrr)>;
def : InstRW<[WriteFCvt], (instrs
    SCVTFSWDri, SCVTFSWHri, SCVTFSWSri, SCVTFSXDri, SCVTFSXHri, SCVTFSXSri, SCVTFUWDri, SCVTFUWHri,
    SCVTFUWSri, SCVTFUXDri, SCVTFUXHri, SCVTFUXSri, UCVTFSWDri, UCVTFSWHri, UCVTFSWSri, UCVTFSXDri,
    UCVTFSXHri, UCVTFSXSri, UCVTFUWDri, UCVTFUWHri, UCVTFUWSri, UCVTFUXDri, UCVTFUXHri, UCVTFUXSri)>;


// Register ALU forms share opcodes with their shifted forms. A shift
// consumes a second integer issue but still counts as one pipeline uop.
def IceCopyX : MCSchedPredicate<CheckAll<[CheckIsReg1Zero, CheckNot<CheckIsReg2Zero>, CheckImmOperand<3, 0>]>>;
def IceRegALU : SchedWriteVariant<[
    SchedVar<RegShiftedPred, [WriteISReg]>, SchedVar<NoSchedPred, [WriteI]>]>;
def IceOrrX : SchedWriteVariant<[
    SchedVar<IceCopyX, [WriteZeroIce]>,
    SchedVar<RegShiftedPred, [WriteISReg]>, SchedVar<NoSchedPred, [WriteI]>]>;
def : InstRW<[IceRegALU], (instregex "^(ADD|SUB|AND|BIC|EOR|EON|ORN)[WX]rs$")>;
def : InstRW<[IceRegALU], (instrs ORRWrs)>;
def : InstRW<[IceOrrX], (instrs ORRXrs)>;
def : InstRW<[IceRegALU], (instregex "^(ADDS|SUBS|ANDS|BICS)[WX]rs$")>;

// Attach the bypass only to a load base. LoadUI has no read in LLVM.
// A GPR pair writes two results with one memory issue. Only the first
// result can bypass to the base of the next load.
def IceLoadBase : SchedReadAdvance<1, [WriteLD, WriteLDIdx]>;
def IcePairHi : SchedWriteRes<[]> { let Latency = 4; }
def : InstRW<[WriteLD, IceLoadBase], (instregex "^LDR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)(ui|ro[WX])$")>;
def : InstRW<[WriteAdr, WriteLD, IceLoadBase], (instregex "^LDR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)(pre|post)$")>;
def : InstRW<[WriteLD, IceLoadBase], (instregex "^LDUR(BB|HH|SBW|SBX|SHW|SHX|SW|W|X)i$")>;
def : InstRW<[WriteLD, IcePairHi, IceLoadBase], (instrs LDPWi, LDPXi)>;
def : InstRW<[WriteAdr, WriteLD, IcePairHi, IceLoadBase],
             (instrs LDPWpre, LDPWpost, LDPXpre, LDPXpost)>;

def : InstRW<[WriteLD, IcePairHi], (instrs LDPSi, LDPDi)>;

// Each Q register consumes a separate 128-bit transfer. Indexed Q pairs
// update the address with an extra issue within the same two uops.
def IcePairUpdate : SchedWriteRes<[IceUnitI]> { let Latency = 1; let NumMicroOps = 0; }
def : InstRW<[WriteLD, WriteLD], (instrs LDPQi)>;
def : InstRW<[IcePairUpdate, WriteLD, WriteLD], (instrs LDPQpre, LDPQpost)>;
def : InstRW<[WriteST, WriteST], (instrs STPQi)>;
def : InstRW<[IcePairUpdate, WriteST, WriteST], (instrs STPQpre, STPQpost)>;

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
def : ReadAdvance<ReadIMA, 2, [WriteIM32, WriteIM64]>;
def : ReadAdvance<ReadID, 0>;
def : ReadAdvance<ReadST, 0>;
def : ReadAdvance<ReadExtrHi, 0>;
def : ReadAdvance<ReadAdrBase, 0>;
def : ReadAdvance<ReadVLD, 0>;

} // SchedModel = IcestormModel
