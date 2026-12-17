//! Every step of the film's cards, painted as it was approved.

use super::*;

/// What the approved motion (commit f956ba8) drew for every step of each
/// card at every part of [`PROGRESSES`], but for the redex's link, which
/// was changed since: the card, the steps, and an FNV-1a digest of every
/// other ink of every frame, and of the light and cover of every pixel
/// those inks paint on every frame of a picture of a few thousand pixels,
/// one picture pixel to one pixel. The display card's is drawn by the same
/// motion with its exhibit the drawing of an X of five pixels on an
/// interleaved display three by three, and the binary and linear algebra
/// cards' with theirs 4104 − 2056 and [[2, 2], [1, 3]] × [1, 2]. In the
/// order the cards are shown.
const PAINTED_AS_APPROVED: [(&str, usize, u64); 8] = [
    ("cards/not", 3, 0x7624_a14b_d679_16e8),
    ("cards/church-add", 6, 0xd67a_11e8_0f68_1b74),
    ("cards/cache", 156, 0xe50c_ca53_f80e_52e1),
    ("cards/display", 121, 0x9e00_66c3_fb74_33ff),
    ("cards/binary-add", 465, 0x7dd4_c3fc_7082_c3bd),
    ("cards/float-add", 8, 0xabf3_8281_8f1f_2765),
    ("cards/matrix", 2, 0x30bc_a140_fef3_2c96),
    ("cards/softmax", 0, 0xcbf2_9ce4_8422_2325),
];

#[test]
fn every_card_step_is_painted_as_approved_but_for_its_link() {
    let colours = colours();
    let mut found = Vec::new();
    for (name, motion, steps) in card_steps() {
        let timing = Timing::new(motion);
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut digested = |bytes: &[u8]| {
            for &byte in bytes {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        for (before, after, provenance) in &steps {
            let tween =
                Tween::new((before, after), provenance, &resting(&colours, before), &colours);
            let link = beside_its_line(before, provenance);
            let whole = PictureBox::union(before.whole(), after.whole());
            for progress in PROGRESSES {
                let within = within_at(&timing, progress);
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                inks.retain(|ink| ink.from != link);
                digested(format!("{inks:?}").as_bytes());
                if whole.right * whole.bottom < 40_000.0 {
                    for value in painted_inks(&inks, whole).into_iter().flatten() {
                        digested(&value.to_le_bytes());
                    }
                }
            }
        }
        found.push((name, steps.len(), digest));
    }
    let expected: Vec<(String, usize, u64)> = PAINTED_AS_APPROVED
        .iter()
        .map(|&(name, counted, digest)| (name.to_owned(), counted, digest))
        .collect();
    assert_eq!(found, expected);
}
