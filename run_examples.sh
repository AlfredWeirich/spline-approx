for file in examples/src/bin/*.rs; do
 cargo run -p spline-approx-examples --bin "$(basename "$file" .rs)"
done