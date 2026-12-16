package dev.bozlak.my_nn_evals.non_planar_regression;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface LabelScaling {
    
    float getLabelScale();

    void scaleLabels(INDArray trainDatasetLabelMatrix, INDArray testDatasetLabelMatrix);
}
