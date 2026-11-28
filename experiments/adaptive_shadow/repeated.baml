function AdaptiveRepeated(model: string) -> PipelineResult[] {
    let m = LoadPipelineModel(model, observation = ObservationMode.Adaptive);
    let healthy = m.predict(NumericCells([[2.0]]), ["x"]);
    let mixed = m.predict(NumericCells([[2.0], [float.nan()], [5.0], [0.0], [1.0]]), ["x"]);
    let repeat = m.predict(NumericCells([[0.0]]), ["x"]);
    [healthy, mixed, repeat]
}
