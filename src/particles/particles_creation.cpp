//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particles_creation.cpp
//! \brief sink-particle creation, following Moon & Ostriker 2025 (ApJ,
//! 10.3847/1538-4357/add477, section 3.4), who simplify Gong & Ostriker 2013.
//!
//! A sink is created in a cell when, simultaneously:
//!   1. the gas density exceeds the Larson-Penston threshold at half a cell,
//!          rho_thr = rho_LP(0.5 dx) = (8.86/pi) c_s^2 / (G dx^2)      [M&O eq. 53]
//!   2. the cell is the LOCAL MINIMUM of the gravitational potential (26-neighbour
//!      test). M&O drop GO13's converging-flow and boundedness checks: the LP
//!      threshold is so high that random compression essentially never reaches it
//!      without collapse, and the potential-minimum condition alone rejects
//!      disk-fragmentation false positives.
//! Nearby candidates are handled by the subsequent control-volume merger.
//!
//! The new particle is created MASSLESS at the cell centre with zero velocity. The AccreteMass task that runs immediately afterwards (same task list,
//! ordered dependency) resets the new control volume and conservatively dumps
//! Delta M_sink = -Delta M_reset into the particle [M&O eq. 54] -- so the sink's
//! initial mass/momentum are exactly the LP-core excess over the reset state, with
//! no double counting and machine-precision total-mass conservation.
//!
//! Creation runs once per step (last RK stage), before accretion. Particle arrays
//! are resized on the host (Kokkos::resize preserves contents); tags are global.

#include <cstdio>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "gravity/gravity.hpp"
#include "particles.hpp"
#include "sink_particles.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace particles {

namespace {
constexpr int MAX_NEW_SINKS = 32;   // initial per-pack candidate capacity

KOKKOS_INLINE_FUNCTION
bool AboveLarsonPenstonThreshold(Real rho, Real dx1, Real thr_fac) {
  return rho > thr_fac/(dx1*dx1);
}
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Particles::CreateSinks
//! \brief create sink particles where rho > rho_LP(dx/2) at a local potential minimum.

TaskStatus Particles::CreateSinks(Driver *pdriver, int stage) {
  if (stage != pdriver->nexp_stages) return TaskStatus::complete;
  if (particle_type != ParticleType::sink || !creation) return TaskStatus::complete;
  if (!(pmy_pack->pmesh->three_d)) return TaskStatus::complete;
  if (pmy_pack->pgrav == nullptr) return TaskStatus::complete;
  if (pmy_pack->phydro == nullptr && pmy_pack->pmhd == nullptr) {
    return TaskStatus::complete;
  }
  SinkTimerScope _st(this, ST_CREATE);
  const bool is_mhd = (pmy_pack->pmhd != nullptr);
  auto u0 = is_mhd ? pmy_pack->pmhd->u0 : pmy_pack->phydro->u0;
  const Real cs = is_mhd ? pmy_pack->pmhd->peos->eos_data.iso_cs
                         : pmy_pack->phydro->peos->eos_data.iso_cs;
  const Real fpg = pmy_pack->pgrav->four_pi_G;
  // rho_thr = (8.86/pi) c_s^2/(G dx^2) with G = fpg/(4 pi)  ->  35.44 c_s^2/(fpg dx^2)
  const Real thr_fac = 4.0*8.86*cs*cs/fpg;

  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int gids = pmy_pack->gids;
  const int nmb = pmy_pack->nmb_thispack;
  const int npart = nprtcl_thispack;

  const bool check_converging_flow = converging_flow;
  const bool finest_only = creation_finest_only;
  const int max_level = pmy_pack->pmesh->max_level;
  auto levels = pmy_pack->pmb->mb_lev.d_view;

  // Test Larson-Penston threshold to determine if there's any creation candidate.
  // If there's candidate, we need to solve the Poisson equation once more, to make
  // density and potential self-consistent.
  int has_candidate = 0;
  Kokkos::parallel_reduce("sink_check_density",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>(
          {0, ks, js, is}, {nmb, ke+1, je+1, ie+1}),
      KOKKOS_LAMBDA(int m, int k, int j, int i, int &found) {
        if (finest_only && levels(m) != max_level) return;
        if (AboveLarsonPenstonThreshold(u0(m, IDN, k, j, i), mbsize.d_view(m).dx1,
                                       thr_fac)) found = 1;
      }, Kokkos::LOr<int>(has_candidate));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &has_candidate, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
#endif
  if (!has_candidate) return TaskStatus::complete;

  // increment LP threshold triggering event log
  ++pmy_pack->pmesh->ecounter.lp_trigger_cycles;

  // Solve Poisson equation to make density-potential pair self-consistent
  pdriver->ExecuteTaskList(pmy_pack->pmesh, "sink_creation_gravity", stage);
  auto phi = pmy_pack->pgrav->phi;

  // ---- scan: candidate cells -> (m,k,j,i) buffer ----
  DvceArray2D<int> cand("sink_cand", MAX_NEW_SINKS, 4);
  DvceArray1D<int> ncand_d("ncand", 1);
  Kokkos::deep_copy(ncand_d, 0);

  auto scan = [&](int capacity) {
  par_for("sink_create_scan", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (finest_only && levels(m) != max_level) return;
    const Real dx1 = mbsize.d_view(m).dx1;
    if (!AboveLarsonPenstonThreshold(u0(m, IDN, k, j, i), dx1, thr_fac)) return;
    if (check_converging_flow &&
        !ConvergingFlow(u0, m, i, j, k, 0.0, 0.0, 0.0)) return;
    // Local potential minimum over 26 neighboring cells
    const Real p0 = phi(m, 0, k, j, i);
    for (int dk = -1; dk <= 1; ++dk) {
      for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
          if (di == 0 && dj == 0 && dk == 0) continue;
          if (phi(m, 0, k+dk, j+dj, i+di) < p0) return;
        }
      }
    }
    const int slot = Kokkos::atomic_fetch_add(&ncand_d(0), 1);
    if (slot < capacity) {
      cand(slot, 0) = m; cand(slot, 1) = k; cand(slot, 2) = j; cand(slot, 3) = i;
    }
  });
  };
  scan(MAX_NEW_SINKS);

  auto ncand_h = Kokkos::create_mirror_view(ncand_d);
  Kokkos::deep_copy(ncand_h, ncand_d);
  int nnew = ncand_h(0);
  // NOTE: no early return for nnew == 0. Every rank must reach the tag-numbering
  // collective below, and the loops between here and there are no-ops when nnew is 0.
  if (nnew > MAX_NEW_SINKS) {
    Kokkos::realloc(cand, nnew, 4);
    Kokkos::deep_copy(ncand_d, 0);
    scan(nnew);
  }

  // Provisional tags must be unique across ranks because the merger keys its results
  // by tag. Number candidates above the permanent-ID counter, using each rank's offset.
  // MergeSinks advances the counter only for surviving newborns and assigns their final
  // IDs. Every rank must reach this collective, including ranks creating no candidates.
  int tag_offset = 0, ncreated_global = nnew;
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {
    std::vector<int> nk(global_variable::nranks, 0);
    MPI_Allgather(&nnew, 1, MPI_INT, nk.data(), 1, MPI_INT, MPI_COMM_WORLD);
    tag_offset = 0;
    for (int r = 0; r < global_variable::my_rank; ++r) tag_offset += nk[r];
    ncreated_global = 0;
    for (int r = 0; r < global_variable::nranks; ++r) ncreated_global += nk[r];
  }
#endif
  const int tag0 = 1 + created_total_ + tag_offset;

  if (nnew <= 0) {
    // This rank created nothing, but another rank may have: RefreshMeshParticleCounts is
    // collective, so it is keyed off the GLOBAL count (identical on every rank) rather
    // than the local one, which would deadlock.
    if (ncreated_global > 0) RefreshMeshParticleCounts();
    return TaskStatus::complete;
  }

  // ---- grow the particle arrays (Kokkos::resize preserves existing columns) ----
  const int npart_new = npart + nnew;
  Kokkos::resize(prtcl_rdata, nrdata, npart_new);
  Kokkos::resize(prtcl_idata, nidata, npart_new);
  auto &prn = prtcl_rdata;
  auto &pin_ = prtcl_idata;

  // Fill new slots: massless at the candidate cell centre with zero velocity; the
  // AccreteMass reset that follows seeds mass/momentum conservatively (M&O eq. 54).
  auto cand_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cand);
  auto msz_h = pmy_pack->pmb->mb_size.h_view;
  for (int n = 0; n < nnew; ++n) {
    const int m = cand_h(n, 0), k = cand_h(n, 1), j = cand_h(n, 2), i = cand_h(n, 3);
    const Real x = msz_h(m).x1min + (static_cast<Real>(i-is) + 0.5)*msz_h(m).dx1;
    const Real y = msz_h(m).x2min + (static_cast<Real>(j-js) + 0.5)*msz_h(m).dx2;
    const Real z = msz_h(m).x3min + (static_cast<Real>(k-ks) + 0.5)*msz_h(m).dx3;
    std::printf("CreateSinks: candidate provisional_tag=%d on rank %d at "
                "(%.5f, %.5f, %.5f) cycle=%d\n",
                tag0 + n, global_variable::my_rank, x, y, z,
                pmy_pack->pmesh->ncycle);
  }

  par_for("sink_create_fill", DevExeSpace(), 0, nnew-1,
  KOKKOS_LAMBDA(const int n) {
    const int m = cand(n, 0), k = cand(n, 1), j = cand(n, 2), i = cand(n, 3);
    const int p = npart + n;
    const Real x = mbsize.d_view(m).x1min
                   + (static_cast<Real>(i-is) + 0.5)*mbsize.d_view(m).dx1;
    const Real y = mbsize.d_view(m).x2min
                   + (static_cast<Real>(j-js) + 0.5)*mbsize.d_view(m).dx2;
    const Real z = mbsize.d_view(m).x3min
                   + (static_cast<Real>(k-ks) + 0.5)*mbsize.d_view(m).dx3;
    prn(IPX, p) = x;  prn(IPY, p) = y;  prn(IPZ, p) = z;
    prn(IPVX, p) = 0.0;
    prn(IPVY, p) = 0.0;
    prn(IPVZ, p) = 0.0;
    prn(IPM, p) = 0.0;
    prn(IPGX, p) = 0.0; prn(IPGY, p) = 0.0; prn(IPGZ, p) = 0.0;
    prn(IPX0, p) = x; prn(IPY0, p) = y; prn(IPZ0, p) = z;
    pin_(PGID, p) = gids + m;
    pin_(PTAG, p) = tag0 + n;
  });

  nprtcl_thispack = npart_new;
  // creation changed the particle count, so refresh the Mesh's global bookkeeping
  // (nprtcl_total / nprtcl_eachrank) that the outputs read. Collective; every rank
  // reaches it because ncreated_global > 0 here implies it on all ranks.
  RefreshMeshParticleCounts();
  return TaskStatus::complete;
}

}  // namespace particles
