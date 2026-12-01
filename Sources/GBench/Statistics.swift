/// The numpy statistics gBench's serving pillar uses, for one-dimensional samples.
enum Statistics {
    /// `np.mean`.
    static func mean(_ values: [Double]) -> Double? {
        values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
    }

    /// `np.percentile(values, p)` with numpy's default linear interpolation, including its
    /// two-sided interpolation formula.
    static func percentile(_ values: [Double], _ p: Double) -> Double? {
        guard !values.isEmpty else {
            return nil
        }
        let sorted = values.sorted()
        let index = Double(sorted.count - 1) * p / 100
        let lower = Int(index.rounded(.down))
        let upper = min(lower + 1, sorted.count - 1)
        let fraction = index - Double(lower)
        let a = sorted[lower]
        let b = sorted[upper]
        let difference = b - a
        return fraction >= 0.5 ? b - difference * (1 - fraction) : a + difference * fraction
    }

    /// `int(np.median(values))`: the middle value, or the mean of the two middle values,
    /// truncated toward zero.
    static func integerMedian(_ values: [Int]) -> Int? {
        guard !values.isEmpty else {
            return nil
        }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        let median = sorted.count.isMultiple(of: 2)
            ? (Double(sorted[middle - 1]) + Double(sorted[middle])) / 2
            : Double(sorted[middle])
        return Int(median)
    }
}
