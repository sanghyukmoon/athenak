//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file meshblock_pack.cpp
//  \brief implementation of constructor and functions in MeshBlockPack class

#include <cstdlib>
#include <iostream>
#include <utility>
#include <memory>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh.hpp"
#include "driver/driver.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "ion-neutral/ion-neutral.hpp"
#include "coordinates/adm.hpp"
#include "z4c/tmunu.hpp"
#include "tasklist/numerical_relativity.hpp"
#include "z4c/z4c.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "z4c/cce/cce.hpp"
#include "diffusion/viscosity.hpp"
#include "diffusion/resistivity.hpp"
#include "radiation/radiation.hpp"
#include "srcterms/turb_driver.hpp"
#include "particles/particles.hpp"
#include "particles/particle_mesh.hpp"
#include "units/units.hpp"
#include "meshblock_pack.hpp"
#include "gravity/gravity.hpp"

//----------------------------------------------------------------------------------------
// MeshBlockPack constructor:

MeshBlockPack::MeshBlockPack(Mesh *pm, int igids, int igide) :
  pmesh(pm),
  gids(igids),
  gide(igide),
  nmb_thispack(igide - igids + 1) {
  // create map for task lists
  tl_map.insert(std::make_pair("before_timeintegrator",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("after_timeintegrator",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("before_stagen",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("stagen",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("after_stagen",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("before_parabolic_stagen",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("parabolic_stagen",std::make_shared<TaskList>()));
  tl_map.insert(std::make_pair("after_parabolic_stagen",std::make_shared<TaskList>()));
}

//----------------------------------------------------------------------------------------
// MeshBlock destructor

MeshBlockPack::~MeshBlockPack() {
  delete pbval_phi_;
  if (ppart  != nullptr) {delete ppart;}
  if (pnr    != nullptr) {delete pnr;}
  if (pdyngr != nullptr) {delete pdyngr;}
  if (ptmunu != nullptr) {delete ptmunu;}
  if (padm   != nullptr) {delete padm;}
  if (pz4c   != nullptr) {
    delete pz4c;
    // cce dump
    for (auto cce : pz4c_cce) {
      delete cce;
    }
    pz4c_cce.resize(0);
  }
  if (pturb  != nullptr) {delete pturb;}
  if (prad   != nullptr) {delete prad;}
  if (pmhd   != nullptr) {delete pmhd;}
  if (phydro != nullptr) {delete phydro;}
  if (punit  != nullptr) {delete punit;}
  delete pcoord;
  delete pmb;
}

//----------------------------------------------------------------------------------------
//! \fn MeshBlockPack::AddMeshBlocks(ParameterInput *pin)
//! \brief Wrapper function for calling MeshBlock constructor inside MeshBlockPack.
//! Allows for passing of pointer to 'this' pack.

void MeshBlockPack::AddMeshBlocks(ParameterInput *pin) {
  pmb = new MeshBlock(this, gids, nmb_thispack);
}

//----------------------------------------------------------------------------------------
//! \fn MeshBlockPack::AddCoordinates(ParameterInput *pin)
//! \brief Wrapper function for calling Coordinates constructor inside MeshBlockPack.
//! Allows for passing of pointer to 'this' pack. Must be called BEFORE AddPhysics()
//! function, since latter uses data inside Coordinates class.

void MeshBlockPack::AddCoordinates(ParameterInput *pin) {
  pcoord = new Coordinates(pin, this);
}

//----------------------------------------------------------------------------------------
// \fn MeshBlockPack::AddPhysics()
// \brief construct physics modules and tasks lists in this MeshBlockPack, based on which
// <blocks> are present in the input file.  Called from main().

void MeshBlockPack::AddPhysics(ParameterInput *pin) {
  int nphysics = 0;
  TaskID none(0);

  // (1) Units.  Create first so that they can be used in other physics constructors
  // Default units are simply code units
  if (pin->DoesBlockExist("units")) {
    punit = new units::Units(pin);
  } else {
    punit = nullptr;
  }

  // (2) HYDRODYNAMICS
  // Create Hydro physics module.  Create TaskLists only for single-fluid hydro
  // (Note TaskLists stored in MeshBlockPack)
  if (pin->DoesBlockExist("hydro")) {
    phydro = new hydro::Hydro(this, pin);
    nphysics++;
    if (!(pin->DoesBlockExist("mhd")) && !(pin->DoesBlockExist("radiation")) &&
        !(pin->DoesBlockExist("adm")) && !(pin->DoesBlockExist("z4c")) ) {
      phydro->AssembleHydroTasks(tl_map);
    }
  } else {
    phydro = nullptr;
  }

  // (3) MHD
  // Create MHD physics module.  Create TaskLists only for single-fluid MHD
  if (pin->DoesBlockExist("mhd")) {
    pmhd = new mhd::MHD(this, pin);
    nphysics++;
    if (!(pin->DoesBlockExist("hydro")) && !(pin->DoesBlockExist("radiation")) &&
        !(pin->DoesBlockExist("adm")) && !(pin->DoesBlockExist("z4c")) ) {
      pmhd->AssembleMHDTasks(tl_map);
    }
  } else {
    pmhd = nullptr;
  }

  // (4) ION_NEUTRAL (two-fluid) MHD
  // Create Ion-Neutral physics module and TaskLists. Error if <hydro> and <mhd> are not
  // both defined as well.
  if (pin->DoesBlockExist("ion-neutral")) {
    pionn = new ion_neutral::IonNeutral(this, pin);   // construct new MHD object
    if (pin->DoesBlockExist("hydro") && pin->DoesBlockExist("mhd") &&
        !(pin->DoesBlockExist("adm")) && !(pin->DoesBlockExist("z4c")) ) {
      pionn->AssembleIonNeutralTasks(tl_map);
      nphysics++;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<ion-neutral> block detected in input file, but either"
                << " <hydro> or <mhd> block missing" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  } else {
    // Error if both <hydro> and <mhd> defined, but not <ion-neutral>
    if (pin->DoesBlockExist("hydro") && pin->DoesBlockExist("mhd")) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Both <hydro> and <mhd> blocks detected in input file, "
                << "but <ion-neutral> block missing" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    pionn = nullptr;
  }

  // (5) RADIATION
  // Create radiation physics module.  Create tasklist.
  if (pin->DoesBlockExist("radiation")) {
    prad = new radiation::Radiation(this, pin);
    nphysics++;
    prad->AssembleRadTasks(tl_map);
  } else {
    prad = nullptr;
  }

  // (6) TURBULENCE DRIVER
  // This is a special module to drive turbulence in hydro, MHD, or both. Cannot be
  // included as a source term since it requires evolving force array via O-U process.
  // Instead, TurbulenceDriver object is stored in MeshBlockPack and tasks for evolving
  // force and adding force to fluid are included in operator_split and stage_run
  // task lists respectively.
  if (pin->DoesBlockExist("turb_driving")) {
    pturb = new TurbulenceDriver(this, pin);
    pturb->IncludeInitializeModesTask(tl_map["before_timeintegrator"], none);
    pturb->IncludeAddForcingTask(tl_map["stagen"], none);
  } else {
    pturb = nullptr;
  }

  // (7) Z4c and ADM
  // Create Z4c and ADM physics module.
  if (pin->DoesBlockExist("z4c")) {
    pz4c = new z4c::Z4c(this, pin);
    padm = new adm::ADM(this, pin);
    ptmunu = nullptr;
    // init cce dump
    pz4c_cce.reserve(0);
    int ncce = pin->GetOrAddInteger("cce", "num_radii", 0);
    pz4c_cce.reserve(ncce);// 10 different components for each radius
    for(int n = 0; n < ncce; ++n) {
      // NOTE: these names are used for pittnull code, so DON'T change the convention
      pz4c_cce.push_back(new z4c::CCE(pmesh, pin,n));
    }
    nphysics++;
  } else {
    pz4c = nullptr;
    if (pin->DoesBlockExist("adm")) {
      padm = new adm::ADM(this, pin);
    } else {
      padm = nullptr;
    }
  }

  // (8) Dynamical Spacetime and Matter (MHD TODO)
  if ((pin->DoesBlockExist("z4c") || pin->DoesBlockExist("adm")) &&
      (pin->DoesBlockExist("hydro")) ) {
    std::cout << "Dynamical metric and hydro not compatible; use MHD instead  "
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if ((pin->DoesBlockExist("z4c") || pin->DoesBlockExist("adm")) &&
      (pin->DoesBlockExist("mhd")) ) {
    pdyngr = dyngr::BuildDynGRMHD(this, pin);
    ptmunu = new Tmunu(this, pin);
  }

  if (pz4c != nullptr || padm != nullptr) {
    pnr = new numrel::NumericalRelativity(this, pin);
    pnr->AssembleNumericalRelativityTasks(tl_map);
  }

  // (9) PARTICLES
  // Create particles module.  Create tasklist.
  if (pin->DoesBlockExist("particles")) {
    ppart = new particles::Particles(this, pin);
    nphysics++;
  } else {
    ppart = nullptr;
  }

  TaskID potential_ready(0);

  // (10) GRAVITY
  // Create gravity physics module.  Create tasklist.
  if (pin->DoesBlockExist("gravity")) {
    // Gravity module uses Multigrid module
    pgrav = new gravity::Gravity(this, pin);
    // Push the gravitating mass-density contributions into the gravity source
    // registry. The solver consumes only the assembled pgrav->rho, so it stays
    // agnostic about what gravitates (gas, particles, ...). Done here -- after all
    // physics modules exist -- to avoid construction-order coupling.
    if (pmhd != nullptr) {
      pgrav->RegisterSourceDensity(&(pmhd->u0), IDN, 1.0);
    } else if (phydro != nullptr) {
      pgrav->RegisterSourceDensity(&(phydro->u0), IDN, 1.0);
    }
    if (ppart != nullptr && ppart->ppm != nullptr) {
      pgrav->RegisterSourceDensity(&(ppart->ppm->dmesh), 0, 1.0);
    }
    potential_ready = AssembleGravityTasks(pin);
    nphysics++;
  } else {
    pgrav = nullptr;
  }
  if (ppart != nullptr) ppart->AssembleTasks(tl_map, potential_ready);

  // Check that at least ONE is requested and initialized.
  // Error if there are no physics blocks in the input file.
  if (nphysics == 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "At least one physics module must be specified in input file." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  return;
}

//----------------------------------------------------------------------------------------
//! Build the refresh used before sink creation and gravity-dependent outputs. The
//! particle integrator uses the same potential communication after each RK solve.
TaskID MeshBlockPack::AssembleGravityTasks(ParameterInput *pin) {
  const bool deposit = ppart != nullptr && ppart->ppm != nullptr;
  TaskID none(0);
  auto init_recv = [this, pin](Driver *, int) {
    if (pbval_phi_ == nullptr) {
      pbval_phi_ = new MeshBoundaryValuesCC(this, pin, false);
      pbval_phi_->InitializeBuffers(1);
    }
    return pbval_phi_->InitRecv(1);
  };

  // The sink force and output derivatives read across block boundaries. On refined
  // meshes restrict before sending, then apply physical boundaries before prolongation.
  auto communicate = [this](TaskList &tasks, TaskID dependency) {
    TaskID send = tasks.AddTask([this](Driver *, int) {
      pgrav->SaveFaceBoundaries();
      if (pmesh->multilevel) {
        pmesh->pmr->RestrictCC(pgrav->phi, pgrav->coarse_phi);
      }
      return pbval_phi_->PackAndSendCC(pgrav->phi, pgrav->coarse_phi);
    }, dependency);
    TaskID recv = tasks.AddTask([this](Driver *, int) {
      return pbval_phi_->RecvAndUnpackCC(pgrav->phi, pgrav->coarse_phi);
    }, send);
    return tasks.AddTask([this](Driver *, int) {
      if (!pmesh->strictly_periodic) {
        pbval_phi_->HydroBCs(this, pbval_phi_->u_in, pgrav->phi);
      }
      if (pmesh->multilevel) {
        pbval_phi_->FillCoarseInBndryCC(pgrav->phi, pgrav->coarse_phi);
        pbval_phi_->ProlongateCC(pgrav->phi, pgrav->coarse_phi);
      }
      pgrav->RestoreFaceBoundaries();
      return TaskStatus::complete;
    }, recv);
  };
  auto clear = [this](TaskList &tasks, TaskID dependency) {
    TaskID send = tasks.AddTask([this](Driver *, int) {
      return pbval_phi_->ClearSend();
    }, dependency);
    tasks.AddTask([this](Driver *, int) { return pbval_phi_->ClearRecv(); }, send);
  };

  auto refresh = std::make_shared<TaskList>();
  tl_map.emplace("refresh_gravity", refresh);
  TaskID ready = refresh->AddTask(init_recv, none);
  if (deposit) ready = ppart->AddDepositTasks(*refresh, ready);
  TaskID solved = refresh->AddTask([this](Driver *driver, int stage) {
    driver->SolveGravity(pmesh, stage);
    return TaskStatus::complete;
  }, ready);
  TaskID received = communicate(*refresh, solved);
  clear(*refresh, received);
  if (deposit) ppart->AddClearDepositTasks(*refresh, received);

  if (!deposit || (ppart->pusher != ParticlesPusher::leapfrog &&
                   ppart->pusher != ParticlesPusher::rk3)) return none;
  tl_map["before_stagen"]->AddTask(init_recv, none);
  clear(*tl_map["after_stagen"], none);
  return communicate(*tl_map["stagen"], none);
}
