use tsci_integrate::kronrod;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for n in [7, 10, 15, 20, 25, 30, 31, 64, 128, 256, 512] {
        let rule = kronrod(n)?;
        for (index, (&node, &weight)) in rule
            .kronrod_nodes()
            .iter()
            .zip(rule.kronrod_weights())
            .enumerate()
        {
            println!(
                "{n},{index},{:016x},{:016x}",
                node.to_bits(),
                weight.to_bits()
            );
        }
    }
    Ok(())
}
