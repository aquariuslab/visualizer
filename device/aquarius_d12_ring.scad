// Aquarius D12 Physical Computational Prototype — Parametric Split-Shell CAD
// Entity: Kovach Enterprises LLC DBA Genesis Conductor (genesisconductor.io)
// Authority / CODEOWNERS: Igor Holt (igor@kovachenterprises.com)

$fn = 96;

// --- Parametric Core Dimensions (mm) ---
R_cav       = 15.0;             // Ellipsoid equatorial radius R
gamma_ar    = 0.75;             // Aspect ratio H/R (tunes invariant K)
H_cav       = R_cav * gamma_ar; // Ellipsoid semi-height H = 11.25 mm
r_star      = R_cav / sqrt(2);  // Exact midplane pressure minimum ring (10.607 mm)

N_nodes     = 12;               // D12 dihedral ring
R_ring      = 90.0;             // Ring pitch radius
d_chan      = 4.0;              // Corner-free inter-cavity channel diameter
R_outer     = 120.0;            // Outer plate radius
plate_thk   = 18.0;             // Half-plate thickness (total stack = 36 mm)

// --- Constant-Inertia Null Control Cylinder (K = 0, Volume Matched) ---
// V_ellipsoid = (4/3)*pi*R^2*H ; V_cyl = pi*R_ref^2*(2*H_cav) => R_ref = R*sqrt(2/3)
R_ref_cyl   = R_cav * sqrt(2/3);

module ellipsoid_cavity() {
    scale([R_cav, R_cav, H_cav])
        sphere(r = 1.0);
}

module d12_coupling_torus() {
    rotate_extrude(angle = 360)
        translate([R_ring, 0, 0])
            circle(d = d_chan);
}

module pressure_tap_r_star() {
    // Micro-tap at exact r_* = R/sqrt(2) on equatorial plane
    translate([r_star, 0, 0])
        cylinder(h = plate_thk + 2, d = 1.5, center = false);
}

module aquarius_lower_plate() {
    difference() {
        // Base monolithic plate (z in [-plate_thk, 0])
        translate([0, 0, -plate_thk])
            cylinder(h = plate_thk, r = R_outer);

        // 12 Ellipsoidal Cavities + r_* sensor ports
        for (i = [0 : N_nodes - 1]) {
            angle = i * (360 / N_nodes);
            rotate([0, 0, angle]) {
                translate([R_ring, 0, 0]) {
                    ellipsoid_cavity();
                    mirror([0, 0, 1]) pressure_tap_r_star();
                }
            }
        }

        // Corner-free D12 toroidal coupling ring
        d12_coupling_torus();

        // Central K = 0 Constant-Inertia Control Cavity (volume-matched)
        cylinder(h = 2 * H_cav, r = R_ref_cyl, center = true);

        // 24 Non-Magnetic M4 Fastener Clearance Holes (12 outer, 12 inner)
        for (i = [0 : N_nodes - 1]) {
            angle = (i + 0.5) * (360 / N_nodes);
            rotate([0, 0, angle]) {
                translate([R_outer - 8, 0, -plate_thk - 1])
                    cylinder(h = plate_thk + 2, d = 4.3);
                translate([R_ring - 30, 0, -plate_thk - 1])
                    cylinder(h = plate_thk + 2, d = 4.3);
            }
        }
    }
}

// Render lower half-shell (mirror across z=0 for upper optical shell)
aquarius_lower_plate();
