use super::{Bytes, Resident};

const STATUS: &str = "Name:\tlambda\nVmPeak:\t  900 kB\nVmHWM:\t    5000 kB\nVmRSS:\t    4096 kB\n";

#[test]
fn a_status_file_states_the_resident_memory_now_and_at_its_peak() {
    assert_eq!(
        Resident::parse(STATUS),
        Some(Resident { now: Bytes(4096 * 1024), peak: Bytes(5000 * 1024) })
    );
}

#[test]
fn a_status_file_without_a_line_or_with_a_malformed_one_states_none() {
    let malformed = [
        "",
        "VmRSS:\t4096 kB\n",
        "VmHWM:\t5000 kB\n",
        "VmHWM:\t5000 kB\nVmRSS:\t\n",
        "VmHWM:\t5000 kB\nVmRSS:\t-1 kB\n",
        "VmHWM:\t5000 kB\nVmRSS:\tmany kB\n",
        "VmHWM:\t5000 kB\nVmRSS:\t4096 MB\n",
        "VmHWM:\t5000 kB\nVmRSS:\t4096\n",
        "VmHWM:\t5000 kB\nVmRSS:\t4096 kB more\n",
        "VmHWM:\t5000 kB\nVmRSS:\t18446744073709551615 kB\n",
    ];
    for status in malformed {
        assert_eq!(Resident::parse(status), None, "{status:?}");
    }
}

#[test]
fn bytes_print_in_decimal_units_and_subtract_down_to_none() {
    assert!((Bytes(2_500_000_000).gigabytes() - 2.5).abs() < 1e-12);
    assert!((Bytes(1_500_000).megabytes() - 1.5).abs() < 1e-12);
    assert_eq!(Bytes(3).saturating_sub(Bytes(5)), Bytes(0));
    assert_eq!(Bytes(5).saturating_sub(Bytes(3)), Bytes(2));
}
