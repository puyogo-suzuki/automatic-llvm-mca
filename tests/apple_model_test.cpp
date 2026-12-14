// Apple Icestorm / Firestorm: values pinned to Dougall Johnson's Apple M1 tables
// (https://dougallj.github.io/applecpu/icestorm-simd.html, firestorm-simd.html, firestorm-int.html,
// firestorm.html; there is no Arm SOG for Apple cores).  Covers the scalar FP move / abs / neg /
// select / compare / convert rows and Firestorm's MOVK and flag-setting / conditional-select rows of
// ModifiedTarget/AArch64/AArch64Sched{Icestorm,Firestorm}.td.
//
//  * desc(): the per-instruction data InstrBuilder takes from the model (latency, resource cycles);
//  * appleCycles(): the Facile prediction of a loop body as mca_tool --mcpu <core> --dependency ooo
//    --facile computes it.

#include "sog_test_support.h"

namespace {

SogInstInfo desc(const char *Cpu, const std::string &Asm) { return sogDesc(Cpu, Asm); }
double appleCycles(const char *Cpu, const std::string &Body) { return sogFacile(Cpu, Body).EstimatedCycles; }

constexpr double kTol = kSogFacileTol;

} // namespace

// FMOV (register), FABS, FNEG, scalar FMAX/FMIN, FCSEL: 2c on the FP pipes (not eliminated).
// FABD, FCVT (precision), FP -> FP forms of FCVT*/SCVTF, FCVTXN: 3c.  FCMP/FCCMP: 2c.
TEST(AppleModelTest, ScalarFpLatencies) {
    for (const char *Cpu : {"icestorm", "firestorm"}) {
        const std::string FP = std::string(Cpu) == "icestorm" ? "IceUnitFP" : "FireUnitFP";
        for (const char *Asm : {"fmov d0, d1", "fmov s0, s1", "fmov h0, h1", "fabs d0, d1", "fneg d0, d1",
                                "fabs v0.2d, v1.2d", "fmaxnm d0, d1, d2", "fmin s0, s1, s2",
                                "fcsel d0, d1, d2, eq"}) {
            SogInstInfo I = desc(Cpu, Asm);
            ASSERT_TRUE(I.Valid) << Cpu << " " << Asm;
            EXPECT_EQ(I.MaxLatency, 2u) << Cpu << " " << Asm;
            EXPECT_EQ(I.ResourceCycles.count(FP), 1u) << Cpu << " " << Asm;
        }
        for (const char *Asm : {"fabd d0, d1, d2", "fcvt s0, d1", "fcvt d0, s1", "fcvtn v0.2s, v1.2d",
                                "fcvtl v0.2d, v1.2s", "fcvtxn s0, d1", "fcvtzs d0, d1", "scvtf v0.2d, v1.2d"}) {
            SogInstInfo I = desc(Cpu, Asm);
            ASSERT_TRUE(I.Valid) << Cpu << " " << Asm;
            EXPECT_EQ(I.MaxLatency, 3u) << Cpu << " " << Asm;
        }
        for (const char *Asm : {"fcmp d0, d1", "fcmpe s0, #0.0", "fccmp d0, d1, #0, eq"})
            EXPECT_EQ(desc(Cpu, Asm).MaxLatency, 2u) << Cpu << " " << Asm;
        // Unchanged neighbours: FADD 3c, FMADD 4c.
        EXPECT_EQ(desc(Cpu, "fadd d0, d1, d2").MaxLatency, 3u) << Cpu;
        EXPECT_EQ(desc(Cpu, "fmadd d0, d1, d2, d3").MaxLatency, 4u) << Cpu;
    }
}

// FP -> GPR conversions: TP 1 (Icestorm) / 0.5 (Firestorm), two FP issues; the latency is only an
// upper bound in the source, so the model keeps 4c.
TEST(AppleModelTest, FpToGprThroughput) {
    SogInstInfo Ice = desc("icestorm", "fcvtzs w0, d1");
    EXPECT_EQ(Ice.MaxLatency, 4u);
    EXPECT_EQ(Ice.ResourceCycles["IceUnitFP"], 2u);
    EXPECT_NEAR(appleCycles("icestorm", "fcvtzs w0, d1\nfcvtzs w2, d3"), 2.0, kTol);
    SogInstInfo Fire = desc("firestorm", "fcvtzs w0, d1");
    EXPECT_EQ(Fire.MaxLatency, 4u);
    EXPECT_EQ(Fire.ResourceCycles["FireUnitFP"], 2u);
    EXPECT_NEAR(appleCycles("firestorm", "fcvtzs w0, d1\nfcvtzs w2, d3\nfcvtzs w4, d5\nfcvtzs w6, d7"), 2.0, kTol);
}

// Firestorm FCSEL: u13/14 only, TP 0.5.  Icestorm FCSEL: u6-7, TP 0.5.
TEST(AppleModelTest, FcselThroughput) {
    SogInstInfo F = desc("firestorm", "fcsel d0, d1, d2, eq");
    EXPECT_EQ(F.ResourceCycles["FireUnitFP"], 1u);
    EXPECT_EQ(F.ResourceCycles["FireUnitFPSel"], 1u);
    EXPECT_NEAR(appleCycles("firestorm", "fcsel d0, d1, d2, eq\nfcsel d3, d4, d5, eq\n"
                                    "fcsel d6, d7, d8, eq\nfcsel d9, d10, d11, eq"), 2.0, kTol);
    EXPECT_NEAR(appleCycles("icestorm", "fcsel d0, d1, d2, eq\nfcsel d3, d4, d5, eq"), 1.0, kTol);
}

// A standalone MOVK merges bits into the previous value on both cores.
TEST(AppleModelTest, Movk) {
    SogInstInfo Ice = desc("icestorm", "movk x0, #1, lsl #16");
    EXPECT_EQ(Ice.MaxLatency, 1u);
    EXPECT_EQ(Ice.ResourceCycles["IceUnitI"], 1u);
    SogInstInfo Fire = desc("firestorm", "movk x0, #1, lsl #16");
    EXPECT_EQ(Fire.MaxLatency, 1u);
    EXPECT_EQ(Fire.ResourceCycles["FireUnitI"], 1u);
    // MOVZ stays eliminated on both.
    EXPECT_TRUE(desc("firestorm", "movz x0, #1").ResourceCycles.empty());
}

// Firestorm flag-setting (immediate) and conditional select / compare: u1-3 only, TP 0.333; other
// ALU operations use any of u1-6.
TEST(AppleModelTest, FirestormFlagSetting) {
    for (const char *Asm : {"subs w0, w1, #1", "adds x0, x1, #1", "cmp x1, #4", "tst w1, #1",
                            "ccmp x1, x2, #0, eq", "ccmn w1, #3, #0, ne", "csel x0, x1, x2, eq",
                            "csinc w0, w1, w2, ne", "cset w0, eq"}) {
        SogInstInfo I = desc("firestorm", Asm);
        ASSERT_TRUE(I.Valid) << Asm;
        EXPECT_EQ(I.MaxLatency, 1u) << Asm;
        EXPECT_EQ(I.ResourceCycles["FireUnitFlg"], 1u) << Asm;
        EXPECT_EQ(I.ResourceCycles["FireUnitI"], 1u) << Asm;
    }
    EXPECT_EQ(desc("firestorm", "add x0, x1, #1").ResourceCycles.count("FireUnitFlg"), 0u);
    // Six independent SUBS: 2 cycles on u1-3.  Three SUBS and three ADD: 1 cycle (u1-3 + u4-6).
    EXPECT_NEAR(appleCycles("firestorm", "subs w1, w11, #1\nsubs w2, w12, #1\nsubs w3, w13, #1\n"
                                    "subs w4, w14, #1\nsubs w5, w15, #1\nsubs w6, w16, #1"), 2.0, kTol);
    EXPECT_NEAR(appleCycles("firestorm", "subs w1, w11, #1\nsubs w2, w12, #1\nsubs w3, w13, #1\n"
                                    "add w4, w14, #1\nadd w5, w15, #1\nadd w6, w16, #1"), 1.0, kTol);
    // Icestorm is unchanged here (SUBS on the three integer units).
    EXPECT_EQ(desc("icestorm", "subs w0, w1, #1").ResourceCycles["IceUnitI"], 1u);
}
