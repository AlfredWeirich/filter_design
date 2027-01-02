//! Normalised analogue Bessel-Thomson lowpass prototype (maximally flat group delay).
//!
//! All poles and `-3.0103 dB` normalisation frequencies for orders `1..=MAX_BESSEL_ORDER` (`24`)
//! are precomputed offline to 80 decimal digits and stored in `const` lookup tables, giving
//! exact, instant $O(N)$ construction with no runtime root-finding overhead.

use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::BesselNorm;
use crate::zpk::AnalogZpk;

/// Maximum supported order for Bessel-Thomson prototypes.
pub const MAX_BESSEL_ORDER: usize = 24;

/// Cumulative slice offsets into [`BESSEL_PAIRS`] for orders `1..=24` (length `MAX_BESSEL_ORDER + 1`).
const BESSEL_PAIR_OFFSETS: [usize; MAX_BESSEL_ORDER + 1] = [
    0, 0, 1, 2, 4, 6, 9, 12, 16, 20, 25, 30, 36, 42, 49, 56, 64, 72, 81, 90, 100, 110, 121, 132,
    144,
];

/// Exact `-3.0103 dB` angular cutoff frequencies $\Omega_{3\text{dB}}$ of the group-delay-normalised
/// Bessel prototypes for orders `1..=24`.
#[allow(clippy::excessive_precision)]
const BESSEL_W3DB: [f64; MAX_BESSEL_ORDER] = [
    1.000_000_000_000_000_00e+0,
    1.361_654_128_716_130_52e+0,
    1.755_672_368_681_210_65e+0,
    2.113_917_674_904_215_84e+0,
    2.427_410_702_152_628_14e+0,
    2.703_395_061_202_921_88e+0,
    2.951_722_147_038_722_77e+0,
    3.179_617_237_510_651_33e+0,
    3.391_693_138_911_660_10e+0,
    3.590_980_594_569_163_48e+0,
    3.779_607_416_439_620_09e+0,
    3.959_150_821_144_285_32e+0,
    4.130_825_499_383_535_98e+0,
    4.295_593_409_533_637_56e+0,
    4.454_233_021_624_377_49e+0,
    4.607_385_465_472_647_92e+0,
    4.755_586_548_961_147_73e+0,
    4.899_289_677_284_488_01e+0,
    5.038_882_681_488_207_61e+0,
    5.174_700_441_742_707_42e+0,
    5.307_034_531_360_917_27e+0,
    5.436_140_703_250_036_00e+0,
    5.562_244_783_787_878_20e+0,
    5.685_547_371_295_963_52e+0,
];

/// Real pole of the group-delay-normalised reverse Bessel polynomial $\theta_N(s)$ for odd
/// orders (`0.0` placeholder for even orders).
#[allow(clippy::excessive_precision)]
const BESSEL_REAL_POLES: [f64; MAX_BESSEL_ORDER] = [
    -1.000_000_000_000_000_00e+0,
    0.0,
    -2.322_185_354_626_085_59e+0,
    0.0,
    -3.646_738_595_329_643_26e+0,
    0.0,
    -4.971_786_858_527_935_68e+0,
    0.0,
    -6.297_019_181_714_968_54e+0,
    0.0,
    -7.622_339_845_796_429_49e+0,
    0.0,
    -8.947_709_674_391_791_02e+0,
    0.0,
    -1.027_310_966_632_247_78e+1,
    0.0,
    -1.159_852_949_233_955_02e+1,
    0.0,
    -1.292_396_305_542_372_79e+1,
    0.0,
    -1.424_940_652_490_145_41e+1,
    0.0,
    -1.557_485_737_307_153_94e+1,
    0.0,
];

/// Upper-half-plane complex pole pairs `(re, im)` (`im > 0`) of the group-delay-normalised
/// reverse Bessel polynomials $\theta_N(s)$ for orders `1..=24` (144 pairs total).
#[allow(clippy::excessive_precision)]
const BESSEL_PAIRS: [(f64, f64); 144] = [
    (-1.50000000000000000e+0, 8.66025403784438647e-1),
    (-1.83890732268695720e+0, 1.75438095978372166e+0),
    (-2.89621060282037217e+0, 8.67234128934503752e-1),
    (-2.10378939717962783e+0, 2.65741804185675272e+0),
    (-3.35195639915353314e+0, 1.74266141618319772e+0),
    (-2.32467430318164523e+0, 3.57102292033797640e+0),
    (-4.24835939586336394e+0, 8.67509673231365606e-1),
    (-3.73570835632581467e+0, 2.62627231144712564e+0),
    (-2.51593224781082139e+0, 4.49267295365394254e+0),
    (-4.75829052815462895e+0, 1.73928606113053654e+0),
    (-4.07013916363813747e+0, 3.51717404770975317e+0),
    (-2.68567687894326574e+0, 5.42069413071674890e+0),
    (-5.58788604326308520e+0, 8.67614445352786460e-1),
    (-5.20484079063688192e+0, 2.61617515264252743e+0),
    (-4.36828921720240241e+0, 4.41444250047153908e+0),
    (-2.83898394889763048e+0, 6.35391129860487682e+0),
    (-6.12936790427427279e+0, 1.73784838348086250e+0),
    (-5.60442181950778142e+0, 3.49815691788609358e+0),
    (-4.63843988718039030e+0, 5.31727167543565114e+0),
    (-2.97926079818007123e+0, 7.29146368834218209e+0),
    (-6.92204490542724612e+0, 8.67665195451221438e-1),
    (-6.61529096547687026e+0, 2.61156792080008987e+0),
    (-5.96752832858778584e+0, 4.38494718894193207e+0),
    (-4.88621956685899958e+0, 6.22498548247156711e+0),
    (-3.10891623364909821e+0, 8.23269945907358745e+0),
    (-7.48422986073193879e+0, 1.73710282075340382e+0),
    (-7.05789238766995314e+0, 3.48901450355582972e+0),
    (-6.30133745487130838e+0, 5.27619174369676828e+0),
    (-5.11564828390827892e+0, 7.13702075889336672e+0),
    (-3.22972208992030602e+0, 9.17711156870857844e+0),
    (-8.25342201141208096e+0, 8.67693572009768816e-1),
    (-7.99727059960143416e+0, 2.60906653694579816e+0),
    (-7.46557124035177042e+0, 4.37016959335456516e+0),
    (-6.61100424995635186e+0, 6.17153499303722970e+0),
    (-5.32970859087582917e+0, 8.05290686425703264e+0),
    (-3.34302330780253342e+0, 1.01242968072408199e+1),
    (-8.83025208414490416e+0, 1.73666640030763054e+0),
    (-8.47059177147718456e+0, 3.48386845066099305e+0),
    (-7.84438027706259622e+0, 5.25490340661196188e+0),
    (-6.90037282614665984e+0, 7.07064431215294896e+0),
    (-5.53068098334403654e+0, 8.97224777515578770e+0),
    (-3.44986722062872316e+0, 1.10739285522161970e+1),
    (-9.58317139364696667e+0, 8.67711028864253165e-1),
    (-9.36314585160955223e+0, 2.60755332438166661e+0),
    (-8.91100055537504426e+0, 4.36160417830244737e+0),
    (-8.19884696998847462e+0, 6.14304107147079674e+0),
    (-7.17239596217181732e+0, 7.97321735418496849e+0),
    (-5.72035238382751889e+0, 9.89470759748915927e+0),
    (-3.55108688338062602e+0, 1.20257380322545245e+1),
    (-1.01709139964400682e+1, 1.73638891945045595e+0),
    (-9.85956722839627922e+0, 3.48067121143276633e+0),
    (-9.32359932060896943e+0, 5.24225889523761694e+0),
    (-8.53245905229834060e+0, 7.03439362551704559e+0),
    (-7.42939699294215380e+0, 8.87898262112151570e+0),
    (-5.90015171366464763e+0, 1.08199991377535732e+1),
    (-3.64735686248830224e+0, 1.29795010707604195e+1),
    (-1.09118860786775031e+1, 8.67722527435720452e-1),
    (-1.07189858189780135e+1, 2.60656700725828948e+0),
    (-1.03251196023414623e+1, 4.35616338060960860e+0),
    (-9.71232633256350378e+0, 6.12576089102176697e+0),
    (-8.84796819650278498e+0, 7.92877285588937165e+0),
    (-7.67324079086715998e+0, 9.78769743836906831e+0),
    (-6.07124138290869982e+0, 1.17478749384808883e+1),
    (-3.73923179716087264e+0, 1.39350284758133826e+1),
    (-1.15080767771397596e+1, 1.73620153790806341e+0),
    (-1.12334368172695439e+1, 3.47854389076469686e+0),
    (-1.07641341775628433e+1, 5.23407490203687632e+0),
    (-1.00802944448577807e+1, 7.01200998269376839e+0),
    (-9.14758867760315453e+0, 8.82599830149333386e+0),
    (-7.90544959593734230e+0, 1.06991450754651672e+1),
    (-6.23458097836041373e+0, 1.26781202290665046e+1),
    (-3.82717378509938682e+0, 1.48921589246642893e+1),
    (-1.22399021368250295e+1, 8.67730500530609374e-1),
    (-1.20681358449367730e+1, 2.60588788173345421e+0),
    (-1.17189487956552908e+1, 4.35247975429983524e+0),
    (-1.11800390165370404e+1, 6.11439409303699536e+0),
    (-1.04300129653021452e+1, 7.90089310331303521e+0),
    (-9.43313222080871295e+0, 9.72590031412845701e+0),
    (-8.12728394509562492e+0, 1.16131317511959930e+1),
    (-6.39097278368397487e+0, 1.36105473490914327e+1),
    (-3.91157229115540830e+0, 1.58507535969377337e+1),
    (-1.28428277968952223e+1, 1.73606905090273320e+0),
    (-1.25970628096647621e+1, 3.47705490010667713e+0),
    (-1.21792312603829385e+1, 5.22845054839089778e+0),
    (-1.15756010654031832e+1, 6.99707637470125718e+0),
    (-1.07635384400032784e+1, 8.79229302167302653e+0),
    (-9.70610240075824858e+0, 1.06283211002462879e+1),
    (-8.33980071913673608e+0, 1.25294838239446239e+1),
    (-6.54109506216141403e+0, 1.45449913030212108e+1),
    (-3.99275891788235287e+0, 1.68106920601116229e+1),
    (-1.35674242831533133e+1, 8.67736254955798278e-1),
    (-1.34125971436066019e+1, 2.60540014717949754e+0),
    (-1.30988224745771632e+1, 4.34986491179146240e+0),
    (-1.26172813166098517e+1, 6.10647987005239646e+0),
    (-1.19530908024999873e+1, 7.88205843424744989e+0),
    (-1.10825803337311520e+1, 9.68609324182857851e+0),
    (-9.96776247886039112e+0, 1.15331147285162466e+1),
    (-8.54389572685003191e+0, 1.34480452734196997e+1),
    (-6.68552687829519020e+0, 1.54813061879236186e+1),
    (-4.07101856181631732e+0, 1.77718690688854561e+1),
    (-1.41758454966718465e+1, 1.73597192062333150e+0),
    (-1.39534092035157160e+1, 3.47597111317722426e+0),
    (-1.35766208612749549e+1, 5.22440890039956735e+0),
    (-1.30355606390933564e+1, 6.98655840634008584e+0),
    (-1.23143977391828976e+1, 8.76926683220488085e+0),
    (-1.13885770616085038e+1, 1.05821807165427919e+1),
    (-1.02191852632161065e+1, 1.24401466224376529e+1),
    (-8.74033556438962006e+0, 1.43686754935611638e+1),
    (-6.82476693409251143e+0, 1.64193622992872789e+1),
    (-4.14659797450375973e+0, 1.87341920428276175e+1),
    (-1.48945843528893634e+1, 8.67740543643443309e-1),
    (-1.47536424385986097e+1, 2.60503795125204540e+0),
    (-1.44686618372437124e+1, 4.34793938175768174e+0),
    (-1.40330932781634010e+1, 6.10073110411552383e+0),
    (-1.34361197161336791e+1, 7.86865613676801207e+0),
    (-1.26611135857968199e+1, 9.65862331612682518e+0),
    (-1.16827519351160070e+1, 1.14804472840832501e+1),
    (-1.04612904800009797e+1, 1.33492928163583466e+1),
    (-8.92978186508876209e+0, 1.52912473797029487e+1),
    (-6.95924808537550195e+0, 1.73590437675544050e+1),
    (-4.21971242559316379e+0, 1.96975790551111263e+1),
    (-1.55075753426512501e+1, 1.73589859237661649e+0),
    (-1.53043906567352364e+1, 3.47515725619321748e+0),
    (-1.49611498944753244e+1, 5.22140210413674972e+0),
    (-1.44704364578362154e+1, 6.97884472323412549e+0),
    (-1.38206873742484859e+1, 8.75273016627861357e+0),
    (-1.29945934955377755e+1, 1.05500481269631654e+1),
    (-1.19661551421253548e+1, 1.23807903502095619e+1),
    (-1.06948732699305386e+1, 1.42604391249180531e+1),
    (-9.11281004097042527e+0, 1.62156456793519058e+1),
    (-7.08934868389862926e+0, 1.83002466133286969e+1),
    (-4.29055095505499463e+0, 2.06619572116557194e+1),
    (-1.62214710880056384e+1, 8.67743825233185214e-1),
    (-1.60921207225181668e+1, 2.60476155757731931e+0),
    (-1.58310328897925766e+1, 4.34647920196004463e+0),
    (-1.54332045451020559e+1, 6.09641528212516581e+0),
    (-1.48905038329625046e+1, 7.85874220895791984e+0),
    (-1.41907367469903908e+1, 9.63872984156538090e+0),
    (-1.33160020548927684e+1, 1.14434620544225309e+1),
    (-1.22396957930760954e+1, 1.32831131222562053e+1),
    (-1.09206262504313309e+1, 1.51734803059778776e+1),
    (-9.28992396558057765e+0, 1.71417655727771600e+1),
    (-7.21540154960073303e+0, 1.92428771355072622e+1),
    (-4.35928056104716159e+0, 2.16272613322099356e+1),
];

/// Creates a normalised analogue Bessel-Thomson lowpass prototype of order `order`
/// using the selected normalisation convention [`BesselNorm`].
///
/// The denominator polynomial is the reverse Bessel polynomial $\theta_N(s)$:
/// $$\theta_0(s) = 1, \quad \theta_1(s) = s + 1, \quad \theta_k(s) = (2k - 1)\theta_{k-1}(s) + s^2 \theta_{k-2}(s).$$
///
/// Poles and `-3 dB` normalisation constants are looked up from precomputed `const` tables
/// (verified to full `f64` precision against a 106-bit double-double Aberth-Ehrlich solver).
/// The DC gain is exactly $|H(0)| = 1$.
///
/// # Examples
///
/// ```
/// use filter_design::{BesselNorm, besselap};
///
/// let h = besselap(4, BesselNorm::Cutoff3dB)?;
/// assert!(h.is_stable());
/// assert!((h.magnitude_omega(1.0) - 0.5_f64.sqrt()).abs() < 1e-6);
/// // Thomson normalisation: unit group delay at DC.
/// let g = besselap(4, BesselNorm::GroupDelay)?;
/// assert!((g.group_delay_omega(0.0) - 1.0).abs() < 1e-6);
/// assert!(besselap(0, BesselNorm::Phase).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn besselap(order: usize, norm: BesselNorm) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_BESSEL_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_BESSEL_ORDER,
        });
    }

    let scale = match norm {
        BesselNorm::GroupDelay => 1.0,
        BesselNorm::Phase => {
            let ln_theta0: f64 = (1..=order).map(|k| ((2 * k - 1) as f64).ln()).sum();
            (ln_theta0 / order as f64).exp()
        }
        BesselNorm::Cutoff3dB => BESSEL_W3DB[order - 1],
    };

    let start = BESSEL_PAIR_OFFSETS[order - 1];
    let end = BESSEL_PAIR_OFFSETS[order];
    let mut poles = Vec::with_capacity(order);
    if !order.is_multiple_of(2) {
        poles.push(Complex64::new(BESSEL_REAL_POLES[order - 1] / scale, 0.0));
    }
    for &(re, im) in &BESSEL_PAIRS[start..end] {
        let p = Complex64::new(re / scale, im / scale);
        poles.push(p);
        poles.push(p.conj());
    }

    let gain = real_product_neg_poles(&poles);
    AnalogZpk::new(Vec::new(), poles, gain)
}

/// Computes $\prod_k (-p_k)$ as the real DC gain factor.
fn real_product_neg_poles(poles: &[Complex64]) -> f64 {
    poles
        .iter()
        .fold(Complex64::new(1.0, 0.0), |acc, &p| acc * (-p))
        .re
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::poly::enforce_conjugate_symmetry;
    use approx::assert_abs_diff_eq;
    use core::f64::consts::{FRAC_1_SQRT_2, TAU};

    /// 106-bit double-double number (`hi + lo`) used only in tests to verify the `const` tables.
    #[derive(Clone, Copy, Debug)]
    struct Dd(f64, f64);

    impl Dd {
        const ZERO: Self = Self(0.0, 0.0);
        const ONE: Self = Self(1.0, 0.0);
    }

    #[derive(Clone, Copy, Debug)]
    struct ComplexDd {
        re: Dd,
        im: Dd,
    }

    impl ComplexDd {
        const ZERO: Self = Self {
            re: Dd::ZERO,
            im: Dd::ZERO,
        };
        const ONE: Self = Self {
            re: Dd::ONE,
            im: Dd::ZERO,
        };
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Dd(s, e)
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> Dd {
        let p = a * b;
        Dd(p, a.mul_add(b, -p))
    }

    #[inline]
    fn dd_add(a: Dd, b: Dd) -> Dd {
        let s = two_sum(a.0, b.0);
        two_sum(s.0, s.1 + a.1 + b.1)
    }

    #[inline]
    fn dd_sub(a: Dd, b: Dd) -> Dd {
        dd_add(a, Dd(-b.0, -b.1))
    }

    #[inline]
    fn dd_mul(a: Dd, b: Dd) -> Dd {
        let p = two_prod(a.0, b.0);
        two_sum(p.0, p.1 + a.0 * b.1 + a.1 * b.0)
    }

    #[inline]
    fn dd_mul_f64(a: Dd, b: f64) -> Dd {
        let p = two_prod(a.0, b);
        two_sum(p.0, p.1 + a.1 * b)
    }

    #[inline]
    fn dd_div(a: Dd, b: Dd) -> Dd {
        let q1 = a.0 / b.0;
        let r1 = dd_sub(a, dd_mul_f64(b, q1));
        let q2 = r1.0 / b.0;
        let r2 = dd_sub(r1, dd_mul_f64(b, q2));
        let q3 = r2.0 / b.0;
        let s = two_sum(q1, q2);
        two_sum(s.0, s.1 + q3)
    }

    #[inline]
    fn cdd_add(a: ComplexDd, b: ComplexDd) -> ComplexDd {
        ComplexDd {
            re: dd_add(a.re, b.re),
            im: dd_add(a.im, b.im),
        }
    }

    #[inline]
    fn cdd_sub(a: ComplexDd, b: ComplexDd) -> ComplexDd {
        ComplexDd {
            re: dd_sub(a.re, b.re),
            im: dd_sub(a.im, b.im),
        }
    }

    #[inline]
    fn cdd_mul(a: ComplexDd, b: ComplexDd) -> ComplexDd {
        ComplexDd {
            re: dd_sub(dd_mul(a.re, b.re), dd_mul(a.im, b.im)),
            im: dd_add(dd_mul(a.re, b.im), dd_mul(a.im, b.re)),
        }
    }

    #[inline]
    fn cdd_div(a: ComplexDd, b: ComplexDd) -> ComplexDd {
        let den = dd_add(dd_mul(b.re, b.re), dd_mul(b.im, b.im));
        ComplexDd {
            re: dd_div(dd_add(dd_mul(a.re, b.re), dd_mul(a.im, b.im)), den),
            im: dd_div(dd_sub(dd_mul(a.im, b.re), dd_mul(a.re, b.im)), den),
        }
    }

    fn reverse_bessel_roots_dd(order: usize) -> Vec<Complex64> {
        const MAX_DD_ITER: usize = 128;
        if order == 1 {
            return vec![Complex64::new(-1.0, 0.0)];
        }
        let mut p_prev2 = vec![Dd::ONE];
        let mut p_prev1 = vec![Dd::ONE, Dd::ONE];
        for k in 2..=order {
            let c = (2 * k - 1) as f64;
            let mut next = vec![Dd::ZERO; k + 1];
            for (dst, &v) in next.iter_mut().zip(p_prev1.iter()) {
                *dst = dd_add(*dst, dd_mul_f64(v, c));
            }
            for (dst, &v) in next[2..].iter_mut().zip(p_prev2.iter()) {
                *dst = dd_add(*dst, v);
            }
            p_prev2 = p_prev1;
            p_prev1 = next;
        }
        let coeffs = p_prev1;
        let r_dd = Dd(coeffs[0].0.powf(1.0 / order as f64), 0.0);
        let mut scaled = vec![Dd::ZERO; order + 1];
        let mut pow_r = Dd::ONE;
        for k in (0..=order).rev() {
            scaled[k] = dd_div(coeffs[k], pow_r);
            pow_r = dd_mul(pow_r, r_dd);
        }
        scaled[order] = Dd::ONE;

        let init_r = 1.0 + 1.0 / order as f64;
        let mut w: Vec<ComplexDd> = (0..order)
            .map(|k| {
                let angle = TAU * k as f64 / order as f64 + 0.137_654;
                ComplexDd {
                    re: Dd(init_r * angle.cos(), 0.0),
                    im: Dd(init_r * angle.sin(), 0.0),
                }
            })
            .collect();

        for _ in 0..MAX_DD_ITER {
            let mut max_step = 0.0_f64;
            for i in 0..order {
                let wi = w[i];
                let mut p = ComplexDd {
                    re: scaled[order],
                    im: Dd::ZERO,
                };
                let mut dp = ComplexDd::ZERO;
                for &ck in scaled[..order].iter().rev() {
                    dp = cdd_add(cdd_mul(dp, wi), p);
                    let pw = cdd_mul(p, wi);
                    p = ComplexDd {
                        re: dd_add(pw.re, ck),
                        im: pw.im,
                    };
                }
                if p.re.0 == 0.0 && p.im.0 == 0.0 {
                    continue;
                }
                let ratio = cdd_div(p, dp);
                let mut sum = ComplexDd::ZERO;
                for (j, &wj) in w.iter().enumerate() {
                    if j != i {
                        let diff = cdd_sub(wi, wj);
                        if diff.re.0 != 0.0 || diff.im.0 != 0.0 {
                            sum = cdd_add(sum, cdd_div(ComplexDd::ONE, diff));
                        }
                    }
                }
                let step = cdd_div(ratio, cdd_sub(ComplexDd::ONE, cdd_mul(ratio, sum)));
                w[i] = cdd_sub(wi, step);
                max_step = max_step.max(step.re.0.hypot(step.im.0));
            }
            if max_step < 1e-18 {
                break;
            }
        }
        let mut roots: Vec<Complex64> = w
            .into_iter()
            .map(|wi| Complex64::new(dd_mul(wi.re, r_dd).0, dd_mul(wi.im, r_dd).0))
            .collect();
        enforce_conjugate_symmetry(&mut roots);
        roots
    }

    #[test]
    fn rejects_invalid_orders() {
        assert_eq!(
            besselap(0, BesselNorm::Cutoff3dB),
            Err(FilterError::InvalidOrder(0))
        );
        assert!(matches!(
            besselap(25, BesselNorm::GroupDelay),
            Err(FilterError::OrderTooHigh { order: 25, max: 24 })
        ));
    }

    #[test]
    fn const_table_matches_double_double_solver_for_all_orders() {
        let sort_poles = |ps: &mut [Complex64]| {
            ps.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
        };
        for order in 1..=MAX_BESSEL_ORDER {
            let mut got = besselap(order, BesselNorm::GroupDelay)
                .unwrap()
                .poles()
                .to_vec();
            let mut expected = reverse_bessel_roots_dd(order);
            sort_poles(&mut got);
            sort_poles(&mut expected);
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    (g - e).norm() < 1e-13 * (1.0 + e.norm()),
                    "order {order}: got {g}, expected {e}"
                );
            }
        }
    }

    #[test]
    fn bessel_normalizations_satisfy_invariants_for_orders_1_to_12() {
        for order in 1..=12 {
            let gd = besselap(order, BesselNorm::GroupDelay).unwrap();
            assert!(gd.is_stable());
            assert_abs_diff_eq!(gd.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(gd.group_delay_omega(0.0), 1.0, epsilon = 1e-12);
            if order >= 4 {
                assert!(
                    (gd.group_delay_omega(0.3) - 1.0).abs() < 1e-4,
                    "Bessel group delay not flat at order {order}"
                );
            }

            let c3 = besselap(order, BesselNorm::Cutoff3dB).unwrap();
            assert!(c3.is_stable());
            assert_abs_diff_eq!(c3.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(c3.magnitude_omega(1.0), FRAC_1_SQRT_2, epsilon = 1e-12);

            let ph = besselap(order, BesselNorm::Phase).unwrap();
            assert!(ph.is_stable());
            assert_abs_diff_eq!(ph.gain(), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(ph.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
        }

        for order in 1..=MAX_BESSEL_ORDER {
            let gd = besselap(order, BesselNorm::GroupDelay).unwrap();
            assert!(gd.is_stable());
            assert_abs_diff_eq!(gd.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(gd.group_delay_omega(0.0), 1.0, epsilon = 1e-11);

            let c3 = besselap(order, BesselNorm::Cutoff3dB).unwrap();
            assert!(c3.is_stable());
            assert_abs_diff_eq!(c3.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(c3.magnitude_omega(1.0), FRAC_1_SQRT_2, epsilon = 1e-11);

            let ph = besselap(order, BesselNorm::Phase).unwrap();
            assert!(ph.is_stable());
            assert_abs_diff_eq!(ph.gain(), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(ph.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
        }
    }
}
