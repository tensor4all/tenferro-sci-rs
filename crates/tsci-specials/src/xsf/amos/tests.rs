//! Unit tests for the internal AMOS complex Bessel and Airy port.
//!
//! Reference values were computed with mpmath 1.4.1 (two working precisions:
//! 50 dps and 80 dps required to agree to `< 1e-30` relative before rounding
//! to binary64).

use core::f64::consts::PI;

use num_complex::Complex;

use super::helpers::asyi;
use super::uniform::{uni1, uni2, unik};
use super::{airy, besh, besi, besj, besk, besy, biry, C64};
use crate::refdata::extended_relative_error_complex;

type Uni = fn(C64, f64, i32, i32, &mut [C64], &mut i32, &mut i32, f64, f64, f64, f64);

fn assert_complex_rel(label: &str, got: Complex<f64>, exp: Complex<f64>, rtol: f64) {
    let scale = exp.norm().max(1e-300);
    let rel = (got - exp).norm() / scale;
    assert!(
        rel <= rtol,
        "{label}: got={got:?}, exp={exp:?}, rel={rel:.3e} > rtol={rtol:.3e}"
    );
}

#[test]
fn bessel_and_hankel_match_mpmath() {
    // (fnu, z, J, Y, I, K, H1, H2) — mpmath 1.4.1 (50 dps vs 80 dps).
    // Covers series (seri), Miller (mlri), Wronskian (wrsk/rati), asymptotic (asyi),
    // uniform asymptotic (uni1, uni2, unk1, unk2, turning points |w2| <= 0.25),
    // and analytic continuation (acon, unk1/unk2 left half-plane).
    #[allow(clippy::type_complexity)]
    let cases: &[(
        f64,
        (f64, f64),
        (f64, f64),
        (f64, f64),
        (f64, f64),
        (f64, f64),
        (f64, f64),
        (f64, f64),
    )] = &[
        (
            0.0,
            (1.5, 2.5),
            (1.09457105254894671e+00, -2.75061489962970995e+00),
            (2.75732989939629913e+00, 1.05809052934019565e+00),
            (-3.78890512803436996e-01, 9.41054390303829869e-01),
            (-1.57971666919322573e-01, -2.50654792730902395e-02),
            (3.64805232087510797e-02, 6.71499976658936331e-03),
            (2.15266158188914236e+00, -5.50794479902600909e+00),
        ),
        (
            0.5,
            (-1.5, 2.5),
            (-1.23428707006111371e+00, 2.58588846145517515e+00),
            (-2.55393030936930598e+00, -1.21307465848568508e+00),
            (9.65225523618652326e-01, -3.69527836437938961e-01),
            (-3.01169788994090926e+00, 1.32338021569223740e+00),
            (-2.12124115754286843e-02, 3.19581520858690654e-02),
            (-2.44736172854679879e+00, 5.13981877082448158e+00),
        ),
        (
            2.3,
            (-5.0, -3.0),
            (-1.62387033848211582e+00, -2.15948748047750616e+00),
            (-2.13863190397099334e+00, 1.62471929088485778e+00),
            (-7.54674197401505076e+00, 1.47987561740330698e+01),
            (-8.15034416519463534e+00, -5.15511243252449205e+01),
            (-3.24858962936697360e+00, -4.29811938444849950e+00),
            (8.48952402742036592e-04, -2.08555765065128774e-02),
        ),
        (
            12.5,
            (10.0, 20.0),
            (-8.13415690330627025e+05, 1.55671810351740848e+06),
            (-1.55671810351740755e+06, -8.13415690330619691e+05),
            (-2.93498804564724537e+02, -2.27687868432212269e+02),
            (3.10179249786291004e-06, 6.52524053558343933e-05),
            (-7.30328441205106426e-09, 8.93408618927537148e-10),
            (-1.62683138066124660e+06, 3.11343620703481603e+06),
        ),
        (
            25.0,
            (30.0, -15.0),
            (5.45972104602977424e+02, -2.25944727803730575e+03),
            (-2.25944728199645533e+03, -5.45972106873433063e+02),
            (1.78086968820401847e+08, 3.73123920112586692e+07),
            (6.87868434811881351e-11, 6.63579699894968776e-12),
            (1.09194421147641037e+03, -4.51889456003376108e+03),
            (-2.27045557266472043e-06, 3.95914945667230759e-06),
        ),
        (
            100.0,
            (100.0, 1.0),
            (9.64325952871864095e-02, 1.91982440629404477e-02),
            (-1.66815390758606602e-01, 3.28073067355615644e-02),
            (7.37986803185551671e+20, 4.59914041042482495e+21),
            (1.16507537287396931e-25, -7.50029745605252109e-25),
            (6.36252885516248451e-02, -1.47617146695666140e-01),
            (1.29239902022747960e-01, 1.86013634821547036e-01),
        ),
        (
            100.3,
            (-100.0, 1.0),
            (6.85936399886873521e-02, 6.19187054051578145e-02),
            (-1.07716450881259196e-01, 2.29430586013768395e-01),
            (3.18246866534866564e+21, -1.62196698286345028e+21),
            (-1.10836629954000354e+22, -1.75429453548569310e+21),
            (-1.60836946025081057e-01, -4.57977454761013744e-02),
            (2.98024226002455761e-01, 1.69635156286417010e-01),
        ),
        (
            120.0,
            (30.0, 120.0),
            (-1.24975413138444964e+27, 1.91602369632770096e+27),
            (-1.91602369632770096e+27, -1.24975413138444964e+27),
            (-2.22464258326700519e+03, -7.89918617678146461e+02),
            (-1.20681736182076011e-06, 2.17412804236484244e-06),
            (-7.37518183346441699e-31, 3.57800214339933070e-31),
            (-2.49950826276889928e+27, 3.83204739265540192e+27),
        ),
        (
            120.0,
            (-120.0, -30.0),
            (-2.22464258326700519e+03, 7.89918617678146461e+02),
            (7.89918618446430287e+02, 2.22464258465109788e+03),
            (-1.24975413138444964e+27, -1.91602369632770096e+27),
            (6.01936596848706661e+27, -3.92621839795088034e+27),
            (-4.44928516791810307e+03, 1.57983723612457675e+03),
            (1.38409289942828123e-06, -7.68283794171577316e-07),
        ),
        (
            0.25,
            (0.1, -0.2),
            (6.18753672985381420e-01, -1.70451647032374615e-01),
            (-1.31294804450518421e+00, -7.46989863867997927e-01),
            (6.08600259623092388e-01, -1.78178513874899636e-01),
            (1.64487223655264980e+00, 1.20388539680978490e+00),
            (1.36574353685337924e+00, -1.48339969153755891e+00),
            (-1.28236190882616424e-01, 1.14249639747280951e+00),
        ),
    ];

    let rtol = 1e-12;
    for &(fnu, (zr, zi), ej, ey, ei, ek, eh1, eh2) in cases {
        let z = Complex::new(zr, zi);
        let mut cy = [Complex::new(0.0, 0.0)];

        assert_eq!(besj(z, fnu, 1, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besj({fnu}, {z})"),
            cy[0],
            Complex::new(ej.0, ej.1),
            rtol,
        );

        assert_eq!(besy(z, fnu, 1, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besy({fnu}, {z})"),
            cy[0],
            Complex::new(ey.0, ey.1),
            rtol,
        );

        assert_eq!(besi(z, fnu, 1, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besi({fnu}, {z})"),
            cy[0],
            Complex::new(ei.0, ei.1),
            rtol,
        );

        assert_eq!(besk(z, fnu, 1, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besk({fnu}, {z})"),
            cy[0],
            Complex::new(ek.0, ek.1),
            rtol,
        );

        assert_eq!(besh(z, fnu, 1, 1, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besh1({fnu}, {z})"),
            cy[0],
            Complex::new(eh1.0, eh1.1),
            rtol,
        );

        assert_eq!(besh(z, fnu, 1, 2, &mut cy), (0, 0));
        assert_complex_rel(
            &format!("besh2({fnu}, {z})"),
            cy[0],
            Complex::new(eh2.0, eh2.1),
            rtol,
        );
    }
}

#[test]
fn airy_and_biry_match_mpmath() {
    // (z, Ai, Ai', Bi, Bi') — mpmath 1.4.1 (50 dps vs 80 dps).
    #[allow(clippy::type_complexity)]
    let cases: &[((f64, f64), (f64, f64), (f64, f64), (f64, f64), (f64, f64))] = &[
        (
            (0.0, 0.0),
            (3.55028053887817219e-01, 0.0),
            (-2.58819403792806824e-01, 0.0),
            (6.14926627446000684e-01, 0.0),
            (4.48288357353826383e-01, 0.0),
        ),
        (
            (0.5, 0.3),
            (2.26347954581077343e-01, -6.80014110966811747e-02),
            (-2.30137062022481520e-01, 3.65231580047566812e-02),
            (8.35490275758407730e-01, 1.58339268885542700e-01),
            (4.94492335519431225e-01, 1.22383194723095529e-01),
        ),
        (
            (-0.5, -0.3),
            (4.86331859935562938e-01, 6.38447194595310880e-02),
            (-2.30418622306574117e-01, 7.00076310013010572e-02),
            (3.89284230355850247e-01, -1.51193780876519773e-01),
            (4.99981372357580167e-01, 6.20349219874344118e-02),
        ),
        (
            (1.5, 2.5),
            (-1.81197417228192215e-01, 7.95492955047931438e-02),
            (3.40103643649425913e-01, 1.82028248272132973e-02),
            (-5.45497731955847387e-01, -1.33617113292351125e-01),
            (-7.38133686120864274e-01, -1.84591371519243728e-02),
        ),
        (
            (-2.5, 1.5),
            (-1.11451793349064243e-01, 2.40475326689003932e+00),
            (3.97305929321335416e+00, -7.16873963629477307e-01),
            (-2.44225754592250199e+00, -1.19698730353271346e-01),
            (7.11291895859803791e-01, 3.90537292463735231e+00),
        ),
        (
            (-5.0, -3.0),
            (1.46426916513271379e+02, 7.45808813288287951e+01),
            (-2.60673085560613970e+02, 2.92427411473040877e+02),
            (7.45811519390203017e+01, -1.46426620451211278e+02),
            (2.92428290961991024e+02, 2.60672650977714625e+02),
        ),
        (
            (8.0, -4.0),
            (9.53699909160575991e-08, -1.57510502349828081e-07),
            (-1.73602386805052160e-07, 5.26752664893901719e-07),
            (8.88300062305534811e+04, 2.75033623154237866e+05),
            (4.48908299624201667e+05, 7.31390662682130467e+05),
        ),
    ];

    let rtol = 1e-13;
    for &((zr, zi), eai, eaip, ebi, ebip) in cases {
        let z = Complex::new(zr, zi);
        let (ai, nz, ierr) = airy(z, 0, 1);
        assert_eq!((nz, ierr), (0, 0));
        assert_complex_rel(
            &format!("airy(0, {z})"),
            ai,
            Complex::new(eai.0, eai.1),
            rtol,
        );

        let (aip, nz, ierr) = airy(z, 1, 1);
        assert_eq!((nz, ierr), (0, 0));
        assert_complex_rel(
            &format!("airy(1, {z})"),
            aip,
            Complex::new(eaip.0, eaip.1),
            rtol,
        );

        let (bi, ierr) = biry(z, 0, 1);
        assert_eq!(ierr, 0);
        assert_complex_rel(
            &format!("biry(0, {z})"),
            bi,
            Complex::new(ebi.0, ebi.1),
            rtol,
        );

        let (bip, ierr) = biry(z, 1, 1);
        assert_eq!(ierr, 0);
        assert_complex_rel(
            &format!("biry(1, {z})"),
            bip,
            Complex::new(ebip.0, ebip.1),
            rtol,
        );

        // Condition-aware Wronskian check: Ai(z)*Bi'(z) - Ai'(z)*Bi(z) = 1 / pi
        let w = ai * bip - aip * bi;
        let w_exp = Complex::new(1.0 / PI, 0.0);
        let w_scale = (ai * bip).norm() + (aip * bi).norm() + w_exp.norm();
        let w_rel = (w - w_exp).norm() / w_scale;
        assert!(
            w_rel <= 1e-13,
            "Airy Wronskian at {z}: rel={w_rel:.3e} > 1e-13"
        );
    }
}

#[test]
fn exponential_scaling_matches_unscaled_and_avoids_overflow() {
    let rtol = 1e-12;
    let z = Complex::new(3.5_f64, -2.25);
    let fnu = 4.25;
    let mut u = [Complex::new(0.0, 0.0)];
    let mut s = [Complex::new(0.0, 0.0)];

    // J, Y: scaled by exp(-|Im(z)|)
    let ey = (-z.im.abs()).exp();
    assert_eq!(besj(z, fnu, 1, &mut u), (0, 0));
    assert_eq!(besj(z, fnu, 2, &mut s), (0, 0));
    assert_complex_rel("besj scale", s[0], u[0] * ey, rtol);

    assert_eq!(besy(z, fnu, 1, &mut u), (0, 0));
    assert_eq!(besy(z, fnu, 2, &mut s), (0, 0));
    assert_complex_rel("besy scale", s[0], u[0] * ey, rtol);

    // I: scaled by exp(-|Re(z)|)
    let ex = (-z.re.abs()).exp();
    assert_eq!(besi(z, fnu, 1, &mut u), (0, 0));
    assert_eq!(besi(z, fnu, 2, &mut s), (0, 0));
    assert_complex_rel("besi scale", s[0], u[0] * ex, rtol);

    // K: scaled by exp(z)
    assert_eq!(besk(z, fnu, 1, &mut u), (0, 0));
    assert_eq!(besk(z, fnu, 2, &mut s), (0, 0));
    assert_complex_rel("besk scale", s[0], u[0] * z.exp(), rtol);

    // H1: scaled by exp(-i*z); H2: scaled by exp(i*z)
    let i_unit = Complex::new(0.0, 1.0);
    assert_eq!(besh(z, fnu, 1, 1, &mut u), (0, 0));
    assert_eq!(besh(z, fnu, 2, 1, &mut s), (0, 0));
    assert_complex_rel("besh1 scale", s[0], u[0] * (-i_unit * z).exp(), rtol);

    assert_eq!(besh(z, fnu, 1, 2, &mut u), (0, 0));
    assert_eq!(besh(z, fnu, 2, 2, &mut s), (0, 0));
    assert_complex_rel("besh2 scale", s[0], u[0] * (i_unit * z).exp(), rtol);

    // Airy: scaled by exp(zeta), Biry: scaled by exp(-|Re(zeta)|)
    let zeta = z * z.sqrt() * (2.0 / 3.0);
    for id in 0..=1 {
        let (au, nz1, e1) = airy(z, id, 1);
        let (as_, nz2, e2) = airy(z, id, 2);
        assert_eq!((nz1, e1, nz2, e2), (0, 0, 0, 0));
        assert_complex_rel("airy scale", as_, au * zeta.exp(), rtol);

        let (bu, e1) = biry(z, id, 1);
        let (bs, e2) = biry(z, id, 2);
        assert_eq!((e1, e2), (0, 0));
        assert_complex_rel("biry scale", bs, bu * (-zeta.re.abs()).exp(), rtol);
    }

    // Large argument where unscaled overflows (ierr = 2) while scaled succeeds (ierr = 0).
    let z_huge_re = Complex::new(750.0, 10.0);
    assert_eq!(besi(z_huge_re, 1.5, 1, &mut u), (0, 2));
    assert_eq!(besi(z_huge_re, 1.5, 2, &mut s), (0, 0));
    assert!(s[0].is_finite() && s[0].norm() > 0.0);

    let z_huge_im = Complex::new(10.0, 750.0);
    assert_eq!(besj(z_huge_im, 1.5, 1, &mut u), (0, 2));
    assert_eq!(besj(z_huge_im, 1.5, 2, &mut s), (0, 0));
    assert!(s[0].is_finite() && s[0].norm() > 0.0);
}

#[test]
fn sequences_satisfy_recurrences_and_wronskians() {
    let rtol = 1e-11;
    let pts = [
        (0.75, Complex::new(2.5, 1.25)),
        (5.2, Complex::new(-12.0, 8.0)),
        (25.0, Complex::new(30.0, -15.0)),
        (95.0, Complex::new(120.0, 30.0)), // exercises buni (nui > 0) and unk1/unk2
        (105.0, Complex::new(-100.0, 40.0)), // exercises uniform analytic continuation
    ];

    for &(fnu, z) in &pts {
        let mut cj = [Complex::new(0.0, 0.0); 5];
        let mut cy = [Complex::new(0.0, 0.0); 5];
        let mut ci = [Complex::new(0.0, 0.0); 5];
        let mut ck = [Complex::new(0.0, 0.0); 5];
        let mut ch1 = [Complex::new(0.0, 0.0); 5];
        let mut ch2 = [Complex::new(0.0, 0.0); 5];

        assert_eq!(besj(z, fnu, 2, &mut cj), (0, 0));
        assert_eq!(besy(z, fnu, 2, &mut cy), (0, 0));
        assert_eq!(besi(z, fnu, 2, &mut ci), (0, 0));
        assert_eq!(besk(z, fnu, 2, &mut ck), (0, 0));
        assert_eq!(besh(z, fnu, 2, 1, &mut ch1), (0, 0));
        assert_eq!(besh(z, fnu, 2, 2, &mut ch2), (0, 0));

        // 3-term recurrences (hold identically for kode = 2 since scale depends only on z)
        for k in 1..4 {
            let v = fnu + k as f64;
            let two_v_over_z = Complex::new(2.0 * v, 0.0) / z;
            assert_complex_rel(
                "J recurrence",
                cj[k - 1] + cj[k + 1],
                two_v_over_z * cj[k],
                rtol,
            );
            assert_complex_rel(
                "Y recurrence",
                cy[k - 1] + cy[k + 1],
                two_v_over_z * cy[k],
                rtol,
            );
            assert_complex_rel(
                "I recurrence",
                ci[k - 1] - ci[k + 1],
                two_v_over_z * ci[k],
                rtol,
            );
            assert_complex_rel(
                "K recurrence",
                ck[k + 1] - ck[k - 1],
                two_v_over_z * ck[k],
                rtol,
            );
            assert_complex_rel(
                "H1 recurrence",
                ch1[k - 1] + ch1[k + 1],
                two_v_over_z * ch1[k],
                rtol,
            );
            assert_complex_rel(
                "H2 recurrence",
                ch2[k - 1] + ch2[k + 1],
                two_v_over_z * ch2[k],
                rtol,
            );
        }

        // Unscaled Wronskians at moderate points where unscaled values are in range
        if z.re.abs() < 40.0 && z.im.abs() < 40.0 {
            assert_eq!(besj(z, fnu, 1, &mut cj[..2]), (0, 0));
            assert_eq!(besy(z, fnu, 1, &mut cy[..2]), (0, 0));
            let w_jy = cj[1] * cy[0] - cj[0] * cy[1];
            let w_jy_exp = Complex::new(2.0 / PI, 0.0) / z;
            let w_jy_scale = (cj[1] * cy[0]).norm() + (cj[0] * cy[1]).norm() + w_jy_exp.norm();
            let w_jy_rel = (w_jy - w_jy_exp).norm() / w_jy_scale;
            assert!(
                w_jy_rel <= 1e-12,
                "W{{J,Y}}({fnu}, {z}): rel={w_jy_rel:.3e} > 1e-12"
            );

            assert_eq!(besi(z, fnu, 1, &mut ci[..2]), (0, 0));
            assert_eq!(besk(z, fnu, 1, &mut ck[..2]), (0, 0));
            let w_ik = ci[0] * ck[1] + ci[1] * ck[0];
            let w_ik_exp = Complex::new(1.0, 0.0) / z;
            let w_ik_scale = (ci[0] * ck[1]).norm() + (ci[1] * ck[0]).norm() + w_ik_exp.norm();
            let w_ik_rel = (w_ik - w_ik_exp).norm() / w_ik_scale;
            assert!(
                w_ik_rel <= 1e-12,
                "W{{I,K}}({fnu}, {z}): rel={w_ik_rel:.3e} > 1e-12"
            );
        }
    }
}

#[test]
fn error_and_underflow_status_codes() {
    let mut cy = [Complex::new(0.0, 0.0); 4];
    let z = Complex::new(1.0, 1.0);
    let zero = Complex::new(0.0, 0.0);

    // ierr = 1: invalid inputs
    assert_eq!(besj(z, -1.0, 1, &mut cy[..1]).1, 1);
    assert_eq!(besj(z, 0.0, 3, &mut cy[..1]).1, 1);
    assert_eq!(besj(z, 0.0, 1, &mut []).1, 1);
    assert_eq!(besk(zero, 0.0, 1, &mut cy[..1]).1, 1);
    assert_eq!(besy(zero, 0.0, 1, &mut cy[..1]).1, 1);
    assert_eq!(besh(z, 0.0, 1, 3, &mut cy[..1]).1, 1);
    assert_eq!(airy(z, 2, 1).2, 1);
    assert_eq!(airy(z, 0, 0).2, 1);
    assert_eq!(biry(z, -1, 1).1, 1);

    // ierr = 3: large argument partial accuracy loss
    let z_large = Complex::new(1e9, 1e8);
    assert_eq!(besj(z_large, 0.5, 2, &mut cy[..1]).1, 3);
    assert_eq!(airy(Complex::new(1e6, 0.0), 0, 2).2, 3);

    // ierr = 4: huge argument complete accuracy loss
    let z_too_large = Complex::new(1e17, 0.0);
    assert_eq!(besj(z_too_large, 0.5, 2, &mut cy[..1]), (0, 4));
    assert_eq!(besk(z_too_large, 0.5, 2, &mut cy[..1]), (0, 4));
    assert_eq!(airy(Complex::new(1e12, 0.0), 0, 2).2, 4);
    assert_eq!(biry(Complex::new(1e12, 0.0), 0, 2).1, 4);

    // nz > 0: underflow on unscaled K and Airy in right half-plane
    let (nz, ierr) = besk(Complex::new(720.0, 0.0), 0.5, 1, &mut cy);
    assert_eq!((nz, ierr), (4, 0));
    assert!(cy.iter().all(|c| *c == zero));

    let (ai, nz, ierr) = airy(Complex::new(120.0, 0.0), 0, 1);
    assert_eq!((ai, nz, ierr), (zero, 1, 0));

    // Partial sequence underflow in seri (tiny z, high order)
    let mut seq = [Complex::new(0.0, 0.0); 6];
    let (nz, ierr) = besi(Complex::new(1e-80, 0.0), 0.0, 1, &mut seq);
    assert_eq!(ierr, 0);
    assert!(nz > 0 && nz < 6);
    assert_complex_rel("seri seq[0]", seq[0], Complex::new(1.0, 0.0), 1e-12);
}

/// Branch fixture generated from the pinned upstream C++ (`amos.h` at scipy/xsf
/// `92888e60c07b78ee6c6709b1d50a4f6079abf43d`) by
/// `scripts/gen_amos_reference.py`: `bknu` small-|z| series, the `uoik`
/// underflow band, exact `z == 0`, the `ierr = 3/4` gates, and the `iform`
/// boundary. Status codes must match exactly, values to `1e-12` relative
/// (`1e-9` for `ierr = 3`, where upstream itself reports partial loss).
#[test]
fn pinned_upstream_branch_fixture() {
    let data = include_str!("../../../tests/data/amos_reference.csv");
    let mut rows = 0;
    let mut branches = std::collections::BTreeSet::new();
    let mut cy = [Complex::new(0.0, 0.0); 8];
    for line in data.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(',').collect();
        let int = |i: usize| f[i].parse::<i32>().unwrap();
        let num = |i: usize| f[i].parse::<f64>().unwrap();
        let (func, m, kode, n) = (f[1], int(2), int(3), int(4) as usize);
        let (fnu, z, k) = (num(5), Complex::new(num(6), num(7)), int(8) as usize);
        let (nz, ierr) = (int(9), int(10));
        let want = Complex::new(num(11), num(12));
        cy.iter_mut().for_each(|c| *c = Complex::new(0.0, 0.0));
        let (got_nz, got_ierr) = match func {
            "besi" => besi(z, fnu, kode, &mut cy[..n]),
            "besj" => besj(z, fnu, kode, &mut cy[..n]),
            "besk" => besk(z, fnu, kode, &mut cy[..n]),
            "besy" => besy(z, fnu, kode, &mut cy[..n]),
            "besh" => besh(z, fnu, kode, m, &mut cy[..n]),
            "airy" => {
                let (v, nz, ierr) = airy(z, m, kode);
                cy[0] = v;
                (nz, ierr)
            }
            "biry" => {
                let (v, ierr) = biry(z, m, kode);
                cy[0] = v;
                (0, ierr)
            }
            other => panic!("unknown function {other}"),
        };
        assert_eq!((got_nz, got_ierr), (nz, ierr), "status: {line}");
        let got = cy[k];
        if want == Complex::new(0.0, 0.0) {
            assert_eq!(got.norm(), 0.0, "{line}: got {got:?}");
        } else {
            let rtol = if ierr == 3 { 1e-9 } else { 1e-12 };
            let rel = (got - want).norm() / want.norm();
            assert!(rel <= rtol, "{line}: got {got:?}, rel {rel:.3e}");
        }
        branches.insert(f[0]);
        rows += 1;
    }
    assert!(rows > 300, "{rows} rows");
    assert_eq!(branches.len(), 6, "{branches:?}");
}

/// Regression for `C64::ln` near the unit circle (`|z| == 1` with `hi < 1`, as
/// in `unhj` on the oscillatory real axis `x > v`) and at `(2, 2)` (`|z|^2 = 8`,
/// which must take the `hypot.ln()` path).
#[test]
fn c64_ln_unit_circle_and_boundary() {
    use super::C64;

    // On the oscillatory real axis, `unhj` evaluates `ln((1 + i sqrt(zb^2 - 1)) / zb)`.
    for &(v, x) in &[
        (1184.395751953125_f64, 3534.51806640625_f64),
        (1006.4598388671875, 3534.51806640625),
        (1008.4598388671875, 1185.395751953125),
    ] {
        let zb = x / v;
        let w = (zb * zb - 1.0).sqrt();
        let za = C64::new(1.0 / zb, w / zb);
        let l = za.ln();
        // True Re(ln(za)) is 0; exact d2m1 keeps |Re(ln(za))| within 1 ulp of 1.
        assert!(
            l.re.abs() <= 2.0 * f64::EPSILON,
            "v={v}, x={x}: Re(ln(za))={:e}",
            l.re
        );
    }
    // At (2, 2), |z|^2 = 8 is far from 1: matches `hypot(2, 2).ln()` bitwise.
    let l22 = C64::new(2.0, 2.0).ln();
    assert_eq!(l22.re.to_bits(), 2.0_f64.hypot(2.0).ln().to_bits());
    assert_eq!(l22.im.to_bits(), 2.0_f64.atan2(2.0).to_bits());
}

// The cases of xsf's `tests/xsf_tests/test_amos.cpp` at
// scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d (BSD-3-Clause, see
// `LICENSE-BSD-3-Clause-xsf`), with upstream's inputs and tolerances. The
// overflow-guard cases hand the routine a sub-slice between two sentinels:
// here an overrun would panic on the slice bound instead of writing past it.

const SENTINEL: Complex<f64> = Complex::new(12345.67, 98765.43);

#[track_caller]
fn assert_xsf_rel(label: &str, got: Complex<f64>, exp: Complex<f64>, rtol: f64) {
    let rel = extended_relative_error_complex(got, exp);
    assert!(
        rel <= rtol,
        "{label}: got={got:?}, exp={exp:?}, rel={rel:.3e} > rtol={rtol:.3e}"
    );
}

/// "amos besj vectorized" (gh-138, gh-145) and "amos besi vectorized"
/// (gh-158): a sequence agrees with the orders computed one at a time.
#[test]
fn xsf_vectorized_orders_match_single_orders() {
    type Routine = fn(Complex<f64>, f64, i32, &mut [Complex<f64>]) -> (i32, i32);
    for (name, f, z, n, rtol) in [
        ("besj", besj as Routine, Complex::new(70.0, -0.7), 15, 5e-13),
        ("besj", besj, Complex::new(-50.0, -50.0), 1000, 5e-13),
        ("besi", besi, Complex::new(0.0, -15.0), 10, 1e-15),
    ] {
        let mut cy = vec![Complex::new(0.0, 0.0); n];
        assert_eq!(f(z, 0.0, 1, &mut cy).1, 0, "{name}({z}) sequence");
        for (i, &value) in cy.iter().enumerate() {
            let mut single = [Complex::new(0.0, 0.0)];
            assert_eq!(f(z, i as f64, 1, &mut single).1, 0, "{name}({z}) order {i}");
            assert_xsf_rel(&format!("{name}({z}) order {i}"), value, single[0], rtol);
        }
    }
}

/// "amos seri buffer overflow gh-92" and "amos buni buffer overflow gh-93".
#[test]
fn xsf_besh_stays_inside_its_output() {
    for (z, n) in [
        (Complex::new(14.0, -3.0), 260),
        (Complex::new(90.0, -3.0), 30),
    ] {
        let mut cy = vec![SENTINEL; n + 2];
        besh(z, 1.0, 1, 1, &mut cy[1..=n]);
        assert_eq!((cy[0], cy[n + 1]), (SENTINEL, SENTINEL), "besh({z}, n={n})");
    }
}

/// "amos asyi buffer overflow gh-158".
#[test]
fn xsf_asyi_stays_inside_its_output() {
    let n = 5;
    let mut y = vec![C64::from(SENTINEL); n + 1];
    let nz = asyi(
        C64::new(700.0, 10.0),
        0.0,
        1,
        n as i32,
        &mut y[..n],
        24.6,
        2.220446049250313e-16,
        700.0,
        664.0,
    );
    assert_eq!(nz, 0);
    assert_eq!(y[n], C64::from(SENTINEL));
}

/// "amos uni1, uni2 and unik early returns", with the constants of `zbesi`.
// Upstream keeps these digits.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
#[test]
fn xsf_uni1_uni2_unik_early_returns() {
    let tol: f64 = 2.220446049250313e-16;
    let r1m5: f64 = 0.30102999566398120;
    let elim = 2.303 * (1021.0 * r1m5 - 3.0);
    let alim = elim + (-2.303 * r1m5 * 52.0).max(-41.45);
    let fnul = 10.0 + 6.0 * ((r1m5 * 52.0).min(18.0) - 3.0);

    for (name, f, z) in [
        ("uni2", uni2 as Uni, C64::new(1.0, 30.0)),
        ("uni1", uni1, C64::new(30.0, 1.0)),
    ] {
        let mut y = [C64::ZERO; 2];
        let (mut nz, mut nlast) = (-1, -1);
        f(
            z, 1000.0, 1, 2, &mut y, &mut nz, &mut nlast, fnul, tol, elim, alim,
        );
        assert_eq!(nz, 2, "{name} on all-underflow");
    }

    let mut init = 0;
    let zero = C64::ZERO;
    let (mut phi, mut zeta1, mut zeta2, mut total) = (zero, zero, zero, zero);
    let mut cwrk = [zero; 16];
    unik(
        C64::new(1e-305, 1e-305),
        1000.0,
        1,
        0,
        tol,
        &mut init,
        &mut phi,
        &mut zeta1,
        &mut zeta2,
        &mut total,
        &mut cwrk,
    );
    assert_eq!(init, 0);
    assert_eq!(phi, C64::new(1.0, 0.0));
}

/// "amos besi loss of significance for Re z < 0": `ierr == 3` on that path.
#[test]
fn xsf_besi_loss_of_significance_left_half_plane() {
    let z = Complex::new(-95381.943943023245, 4346.9032242895491);
    let mut cy = [Complex::new(0.0, 0.0)];
    assert_eq!(besi(z, 0.0, 2, &mut cy).1, 3);
    let exp = Complex::new(0.0006042135459882409, 0.0011409675073574123);
    assert_xsf_rel("besi(0, z)", cy[0], exp, 5e-14);
}
