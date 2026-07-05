import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class MLService {
  late Interpreter _interpreter;
  late Map<String, dynamic> _metadata;

  bool _isReady = false;
  bool get isReady => _isReady;

  Future<void> initialize() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/model_best.tflite');
      final metadataStr = await rootBundle.loadString('assets/model_metadata.json');
      _metadata = jsonDecode(metadataStr);
      _isReady = true;
    } catch (e) {
      print('Gagal memuat model: $e');
    }
  }

  String predict(Map<String, dynamic> inputData) {
    if (!_isReady) return "Model belum siap";

    final featureColumns = List<String>.from(_metadata['feature_columns']);
    final scalerMeans = List<double>.from(_metadata['scaler_means'].map((e) => (e as num).toDouble()));
    final scalerScales = List<double>.from(_metadata['scaler_scales'].map((e) => (e as num).toDouble()));
    final classNames = List<String>.from(_metadata['class_names']);

    // Pemetaan input sesuai feature_columns
    List<double> inputRow = List<double>.filled(featureColumns.length, 0.0);

    for (int i = 0; i < featureColumns.length; i++) {
      String col = featureColumns[i];
      if (inputData.containsKey(col)) {
        inputRow[i] = (inputData[col] as num).toDouble();
      }
    }

    // 7 Kolom pertama adalah numeric_columns yang perlu di scale
    // Berdasarkan training, NUMERIC_COLS ada 7
    for (int i = 0; i < 7; i++) {
      inputRow[i] = (inputRow[i] - scalerMeans[i]) / scalerScales[i];
    }

    // Reshape ke [1, features, 1] sesuai format 1D-CNN/LSTM
    var inputTensor = [inputRow.map((e) => [e]).toList()];
    
    // Output tensor [1, n_classes]
    var outputTensor = List<double>.filled(classNames.length, 0.0).reshape([1, classNames.length]);

    // Jalankan inferensi
    _interpreter.run(inputTensor, outputTensor);

    // Ambil hasil
    List<double> probabilities = (outputTensor[0] as List).cast<double>();
    
    double maxProb = -1.0;
    int maxIdx = -1;
    for (int i = 0; i < probabilities.length; i++) {
      if (probabilities[i] > maxProb) {
        maxProb = probabilities[i];
        maxIdx = i;
      }
    }

    final String className = classNames[maxIdx];
    final String confidence = (maxProb * 100).toStringAsFixed(1);
    
    return "$className ($confidence%)";
  }

  void close() {
    _interpreter.close();
  }
}
