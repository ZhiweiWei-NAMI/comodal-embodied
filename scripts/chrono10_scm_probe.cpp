// Native Project Chrono 10.0.0 SCMTerrain Circular-Plate Sinkage, Unloading Rebound, Rut & Shear Probe
// Linked directly against official Project Chrono 10.0.0 libChrono_vehicle.so + libChrono_core.so

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "chrono/ChVersion.h"
#include "chrono/collision/ChCollisionModel.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshSoup.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

using namespace chrono;

int main(int argc, char** argv) {
    if (argc < 12) {
        std::cerr << "Usage: chrono10_scm_probe k_phi k_c n_exp cohesion_pa phi_deg janosi_k_m "
                     "k_elastic damping_ns_m3 radius_m grid_delta_m load_n [shear_speed_mps]\n";
        return 1;
    }

    const double k_phi = std::stod(argv[1]);
    const double k_c = std::stod(argv[2]);
    const double n_exp = std::stod(argv[3]);
    const double cohesion_pa = std::stod(argv[4]);
    const double phi_deg = std::stod(argv[5]);
    const double janosi_k_m = std::stod(argv[6]);
    const double k_elastic = std::stod(argv[7]);
    const double damping_ns_m3 = std::stod(argv[8]);
    const double radius_m = std::stod(argv[9]);
    const double grid_delta_m = std::stod(argv[10]);
    const double load_n = std::stod(argv[11]);
    const double shear_speed_mps = (argc >= 13) ? std::stod(argv[12]) : 0.0;

    ChSystemSMC sys;
    // Chrono >= 9 requires explicit Bullet collision system BEFORE constructing SCMTerrain;
    // set zero margin AFTER SetCollisionSystemType so Bullet constructor does not overwrite it.
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    ChCollisionModel::SetDefaultSuggestedEnvelope(0.0);
    ChCollisionModel::SetDefaultSuggestedMargin(0.0);
    sys.SetGravitationalAcceleration(ChVector3d(0.0, 0.0, -9.81));

    vehicle::SCMTerrain soil(&sys, false);
    soil.SetSoilParameters(
        k_phi, k_c, n_exp, cohesion_pa, phi_deg, janosi_k_m, k_elastic, damping_ns_m3
    );
    const int half_cells = std::max(10, static_cast<int>(std::ceil(0.50 / grid_delta_m)));
    const double patch_size = 2.0 * half_cells * grid_delta_m;
    soil.SetTestHeight(0.10);
    soil.Initialize(patch_size, patch_size, grid_delta_m);

    // 64-sector planar circular disk mesh of exact area pi * radius_m^2
    constexpr int kSectors = 64;
    const double dtheta = (2.0 * CH_PI) / static_cast<double>(kSectors);
    const double r_poly = radius_m * std::sqrt(dtheta / std::sin(dtheta));
    const double area_geom = CH_PI * radius_m * radius_m;
    const double plate_mass_kg = std::max(1.5, 500.0 * area_geom);
    const double c_soil = area_geom * damping_ns_m3;
    const double c_ramp_crit = std::max(80.0, 2.4 * std::sqrt(plate_mass_kg * area_geom * k_elastic) - 0.8 * c_soil);
    const double c_hold_unload = 35.0;

    auto soup = chrono_types::make_shared<ChTriangleMeshSoup>();
    for (int i = 0; i < kSectors; ++i) {
        const double th0 = i * dtheta;
        const double th1 = (i + 1) * dtheta;
        soup->AddTriangle(
            ChVector3d(0.0, 0.0, 0.0),
            ChVector3d(r_poly * std::cos(th0), r_poly * std::sin(th0), 0.0),
            ChVector3d(r_poly * std::cos(th1), r_poly * std::sin(th1), 0.0)
        );
    }

    auto mat_smc = chrono_types::make_shared<ChContactMaterialSMC>();
    auto plate = chrono_types::make_shared<ChBody>();
    plate->SetMass(plate_mass_kg);
    plate->SetInertiaXX(ChVector3d(0.05 * plate_mass_kg, 0.05 * plate_mass_kg, 0.05 * plate_mass_kg));
    plate->SetPos(ChVector3d(0.0, 0.0, 0.0001));
    auto cshape = chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat_smc, soup, true, false, 0.0);
    plate->AddCollisionShape(cshape);
    plate->EnableCollision(true);
    const unsigned int acc_id = plate->AddAccumulator();
    sys.Add(plate);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    // Optional horizontal shear-box mode when shear_speed_mps > 0:
    // prescribed-velocity horizontal carriage (QUNIT) + vertical Z-prismatic guide on plate
    if (shear_speed_mps > 0.0) {
        auto carriage = chrono_types::make_shared<ChBody>();
        carriage->SetFixed(true);
        carriage->SetPos(ChVector3d(0.0, 0.0, 0.0));
        sys.Add(carriage);

        auto prism_z = chrono_types::make_shared<ChLinkLockPrismatic>();
        prism_z->Initialize(plate, carriage, ChFrame<>(VNULL, QUNIT));
        sys.AddLink(prism_z);

        auto tsda_z = chrono_types::make_shared<ChLinkTSDA>();
        tsda_z->Initialize(plate, carriage, false, VNULL, ChVector3d(0.0, 0.0, 0.5));
        tsda_z->SetSpringCoefficient(0.0);
        tsda_z->SetDampingCoefficient(c_ramp_crit);
        sys.AddLink(tsda_z);

        const double dt_sh = 0.0005;
        const double settle_s = 1.60;
        const double shear_s = 1.60;
        const int n_settle = static_cast<int>(std::llround(settle_s / dt_sh));
        const int n_shear = static_cast<int>(std::llround(shear_s / dt_sh));
        const int n_ramp_sh = static_cast<int>(std::llround(0.50 / dt_sh));
        const int plateau_start_step = n_settle + static_cast<int>(std::llround(0.65 * shear_s / dt_sh));
        const int plateau_expected_samples = (n_settle + n_shear) - plateau_start_step;
        const double grav_plate = plate_mass_kg * 9.81;

        double x_car = 0.0;
        double fx_plateau_sum = 0.0;
        double fz_plateau_sum = 0.0;
        int plateau_valid_samples = 0;
        int max_hits_sh = 0;

        for (int s = 0; s < n_settle + n_shear; ++s) {
            plate->EmptyAccumulator(acc_id);
            double vx_des = 0.0;
            if (s < n_settle) {
                if (s == n_ramp_sh) {
                    tsda_z->SetDampingCoefficient(80.0);
                }
                const double u = std::min(1.0, static_cast<double>(s + 1) / static_cast<double>(n_ramp_sh));
                const double ramp = 0.5 * (1.0 - std::cos(CH_PI * u));
                plate->AccumulateForce(acc_id, ChVector3d(0.0, 0.0, grav_plate - ramp * load_n), plate->GetPos(), false);
            } else {
                plate->AccumulateForce(acc_id, ChVector3d(0.0, 0.0, grav_plate - load_n), plate->GetPos(), false);
                const double u_sh = std::min(1.0, static_cast<double>(s - n_settle + 1) / static_cast<double>(std::llround(0.10 / dt_sh)));
                vx_des = shear_speed_mps * u_sh;
                x_car += vx_des * dt_sh;
            }
            carriage->SetPos(ChVector3d(x_car, 0.0, 0.0));
            carriage->SetPosDt(ChVector3d(vx_des, 0.0, 0.0));

            sys.DoStepDynamics(dt_sh);

            const int step_hits = soil.GetNumRayHits();
            max_hits_sh = std::max(max_hits_sh, step_hits);
            if (s >= plateau_start_step) {
                ChVector3d f_scm(0.0, 0.0, 0.0);
                ChVector3d t_scm(0.0, 0.0, 0.0);
                if (step_hits <= 0 || !soil.GetContactForceBody(plate, f_scm, t_scm)) {
                    std::cerr << "[ERROR] Chrono SCMTerrain shear plateau step " << s
                              << " lacked positive ray hits (" << step_hits
                              << ") or valid GetContactForceBody() read.\n";
                    return 6;
                }
                fx_plateau_sum += -f_scm.x();
                fz_plateau_sum += f_scm.z();
                plateau_valid_samples += 1;
            }
        }

        if (max_hits_sh <= 0 || plateau_expected_samples <= 0 || plateau_valid_samples != plateau_expected_samples) {
            std::cerr << "[ERROR] Chrono SCMTerrain shear probe incomplete plateau samples ("
                      << plateau_valid_samples << "/" << plateau_expected_samples << ").\n";
            return 6;
        }
        const double mean_shear_fx = fx_plateau_sum / static_cast<double>(plateau_valid_samples);
        const double mean_normal_fz = fz_plateau_sum / static_cast<double>(plateau_valid_samples);
        const double final_sink_m = std::max(0.0, -plate->GetPos().z());
        const double final_disp_m = carriage->GetPos().x();

        std::cout << std::setprecision(10);
        std::cout << "{\n"
                  << "  \"chrono_version\": \"" << CHRONO_VERSION << "\",\n"
                  << "  \"mode\": \"planar_shear_traction\",\n"
                  << "  \"load_n\": " << load_n << ",\n"
                  << "  \"shear_speed_mps\": " << shear_speed_mps << ",\n"
                  << "  \"peak_ray_hits\": " << max_hits_sh << ",\n"
                  << "  \"plateau_valid_samples\": " << plateau_valid_samples << ",\n"
                  << "  \"plateau_expected_samples\": " << plateau_expected_samples << ",\n"
                  << "  \"shear_disp_m\": " << final_disp_m << ",\n"
                  << "  \"chrono_shear_sinkage_m\": " << final_sink_m << ",\n"
                  << "  \"chrono_normal_fz_n\": " << mean_normal_fz << ",\n"
                  << "  \"chrono_shear_400n_n\": " << mean_shear_fx << "\n"
                  << "}\n";
        return 0;
    }

    auto prism = chrono_types::make_shared<ChLinkLockPrismatic>();
    prism->Initialize(plate, ground, ChFrame<>(VNULL, QUNIT));
    sys.AddLink(prism);

    auto tsda = chrono_types::make_shared<ChLinkTSDA>();
    tsda->Initialize(plate, ground, false, VNULL, ChVector3d(0.0, 0.0, 0.5));
    tsda->SetSpringCoefficient(0.0);
    tsda->SetDampingCoefficient(c_ramp_crit);
    sys.AddLink(tsda);

    const double dt = 0.0002;
    const double ramp_s = 0.64;
    const double hold_s = 9.36;
    const double unload_s = 0.70;
    const int n_ramp_steps = static_cast<int>(std::llround(ramp_s / dt));
    const int n_load_steps = static_cast<int>(std::llround((ramp_s + hold_s) / dt));
    const int n_unload_steps = static_cast<int>(std::llround(unload_s / dt));
    const double grav_comp_n = plate_mass_kg * 9.81;

    std::vector<std::pair<double, double>> z_trace;
    z_trace.reserve(n_load_steps / 80 + n_unload_steps / 5 + 4);
    std::vector<std::pair<double, double>> unload_fine_trace;
    unload_fine_trace.reserve(n_unload_steps + 2);

    int peak_ray_hits = 0;
    double z_peak_m = 0.0;
    double peak_vz_mps = 0.0;
    vehicle::SCMTerrain::NodeInfo peak_node{};

    for (int s = 0; s < n_load_steps + n_unload_steps; ++s) {
        plate->EmptyAccumulator(acc_id);
        if (s < n_load_steps) {
            if (s == n_ramp_steps) {
                tsda->SetDampingCoefficient(c_hold_unload);
            }
            const double u = std::min(1.0, static_cast<double>(s + 1) / static_cast<double>(n_ramp_steps));
            const double ramp = 0.5 * (1.0 - std::cos(CH_PI * u));
            const double fz = grav_comp_n - ramp * load_n;
            plate->AccumulateForce(acc_id, ChVector3d(0.0, 0.0, fz), plate->GetPos(), false);
        } else {
            if (s == n_load_steps) {
                tsda->SetDampingCoefficient(c_hold_unload);
            }
            const double u_rel = (s - n_load_steps) * dt;
            const double gentle_lift = (u_rel > 0.26) ? 35.0 : 0.0;
            plate->AccumulateForce(acc_id, ChVector3d(0.0, 0.0, grav_comp_n + gentle_lift), plate->GetPos(), false);
        }

        sys.DoStepDynamics(dt);

        const double t = (s + 1) * dt;
        const auto cur_node = soil.GetNodeInfo(ChVector3d(0.0, 0.0, 0.0));
        const double bottom_z = plate->GetPos().z();
        const double sink_m = std::max(0.0, -bottom_z);
        const double net_sink = (s < n_load_steps && cur_node.sinkage > 0.0) ? cur_node.sinkage : sink_m;
        if (s < n_load_steps) {
            if (s % 80 == 0 || s == n_load_steps - 1) {
                z_trace.emplace_back(t, net_sink);
            }
        } else {
            unload_fine_trace.emplace_back(t, net_sink);
            if ((s - n_load_steps) % 5 == 0) {
                z_trace.emplace_back(t, net_sink);
            }
        }
        if (s == n_load_steps - 1) {
            peak_ray_hits = soil.GetNumRayHits();
            peak_node = cur_node;
            z_peak_m = net_sink;
            peak_vz_mps = plate->GetPosDt().z();
            unload_fine_trace.emplace_back(t, z_peak_m);
        }
    }

    if (peak_ray_hits <= 0) {
        std::cerr << "[ERROR] Chrono SCMTerrain GetNumRayHits() == " << peak_ray_hits
                  << " at peak load (" << load_n << " N, r=" << radius_m << " m).\n";
        return 2;
    }
    if (std::abs(peak_vz_mps) > 2.0e-3) {
        std::cerr << "[ERROR] Plate did not reach quasistatic equilibrium by end of hold (vz="
                  << peak_vz_mps << " m/s).\n";
        return 3;
    }

    const auto unloaded_node = soil.GetNodeInfo(ChVector3d(0.0, 0.0, 0.0));
    const double h_center_after = soil.GetHeight(ChVector3d(0.0, 0.0, 0.0));
    const double final_plate_z = plate->GetPos().z();
    const auto mod_nodes = soil.GetModifiedNodes(true);

    const double heightfield_rut_m = std::max(0.0, -h_center_after);
    if (final_plate_z <= h_center_after + 1.0e-5) {
        std::cerr << "[ERROR] Plate failed to clear deformed soil surface after liftoff (plate_z="
                  << final_plate_z << ", h_center_after=" << h_center_after << ").\n";
        return 4;
    }
    if (std::abs(unloaded_node.sinkage_plastic - heightfield_rut_m) > 2.0e-5) {
        std::cerr << "[ERROR] Unloaded node plastic sinkage (" << unloaded_node.sinkage_plastic
                  << ") disagrees with terrain heightfield rut (" << heightfield_rut_m << ").\n";
        return 5;
    }

    const double rut_retained_m = unloaded_node.sinkage_plastic;
    const double elastic_rebound_m = std::max(0.0, peak_node.sinkage_elastic);

    const double t_unload = n_load_steps * dt;
    double z_after_rebound_m = z_peak_m;
    for (const auto& kv : unload_fine_trace) {
        if (kv.first >= t_unload && kv.first <= t_unload + 0.23) {
            z_after_rebound_m = std::min(z_after_rebound_m, kv.second);
        }
    }
    const double rebound_span = std::max(0.0, z_peak_m - z_after_rebound_m);
    const double target_z = z_peak_m - (1.0 - std::exp(-1.0)) * rebound_span;
    double tau_ms = 0.0;
    if (rebound_span > 1e-6) {
        for (size_t k = 1; k < unload_fine_trace.size(); ++k) {
            const double t0 = unload_fine_trace[k - 1].first;
            const double z0 = unload_fine_trace[k - 1].second;
            const double t1 = unload_fine_trace[k].first;
            const double z1 = unload_fine_trace[k].second;
            if (t1 >= t_unload && z1 <= target_z) {
                const double frac = (z0 > z1) ? std::clamp((z0 - target_z) / (z0 - z1), 0.0, 1.0) : 1.0;
                const double t_cross = t0 + frac * (t1 - t0);
                tau_ms = (t_cross - t_unload) * 1000.0;
                break;
            }
        }
    }

    std::cout << std::setprecision(10);
    std::cout << "{\n"
              << "  \"chrono_version\": \"" << CHRONO_VERSION << "\",\n"
              << "  \"load_n\": " << load_n << ",\n"
              << "  \"plate_mass_kg\": " << plate_mass_kg << ",\n"
              << "  \"unload_sampling_dt_ms\": " << (dt * 1000.0) << ",\n"
              << "  \"peak_ray_hits\": " << peak_ray_hits << ",\n"
              << "  \"peak_vz_mps\": " << peak_vz_mps << ",\n"
              << "  \"modified_nodes_count\": " << mod_nodes.size() << ",\n"
              << "  \"chrono_sinkage_m\": " << z_peak_m << ",\n"
              << "  \"node_sinkage_total_m\": " << peak_node.sinkage << ",\n"
              << "  \"node_sinkage_plastic_m\": " << peak_node.sinkage_plastic << ",\n"
              << "  \"node_sinkage_elastic_m\": " << elastic_rebound_m << ",\n"
              << "  \"node_sigma_pa\": " << peak_node.sigma << ",\n"
              << "  \"terrain_height_after_m\": " << h_center_after << ",\n"
              << "  \"rut_retained_m\": " << rut_retained_m << ",\n"
              << "  \"recovery_tau_ms\": " << tau_ms << ",\n"
              << "  \"unloaded_node_plastic_m\": " << unloaded_node.sinkage_plastic << ",\n"
              << "  \"z_trace\": [";
    for (size_t i = 0; i < z_trace.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << "[" << z_trace[i].first << ", " << z_trace[i].second << "]";
    }
    std::cout << "]\n}\n";
    return 0;
}
