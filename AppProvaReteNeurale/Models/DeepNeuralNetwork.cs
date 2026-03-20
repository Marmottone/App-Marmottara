using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AppProvaReteNeurale.Models
{
  class DeepNeuralNetwork
  {
    private int[] _layerSizes;
    private List<double[,]> _weights;
    private List<double[]> _biases;
    private double _learningRate = 0.0005; // LR più basso per stabilità con ReLU
    private Random _rnd = new Random();

    public DeepNeuralNetwork(int[] sizes)
    {
      _layerSizes = sizes;
      _weights = new List<double[,]>();
      _biases = new List<double[]>();

      for (int i = 0; i < sizes.Length - 1; i++)
      {
        _weights.Add(CreateRandomMatrix(sizes[i], sizes[i + 1]));
        _biases.Add(CreateRandomArray(sizes[i + 1]));
      }
    }

    // --- Funzioni di Attivazione ---
    private double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));
    private double SigmoidDerivative(double val) => val * (1.0 - val);
    private double Relu(double x) => x > 0 ? x : x * 0.01; // Lascia passare un minimo segnale anche se negativo
    private double ReluDerivative(double val) => val > 0 ? 1 : 0.01;

    public double[] Predict(float[] inputs)
    {
      double[] current = inputs.Select(x => (double)x).ToArray();
      for (int i = 0; i < _weights.Count; i++)
      {
        current = CalculateLayer(current, _weights[i], _biases[i], i == _weights.Count - 1);
      }
      return current;
    }

    private double[] CalculateLayer(double[] inputs, double[,] weights, double[] biases, bool isLastLayer)
    {
      int outSize = weights.GetLength(1);
      double[] output = new double[outSize];

      for (int j = 0; j < outSize; j++)
      {
        double sum = 0;
        for (int i = 0; i < weights.GetLength(0); i++) sum += inputs[i] * weights[i, j];
        // ReLU per i nascosti, Sigmoide per l'ultimo
        output[j] = isLastLayer ? Sigmoid(sum + biases[j]) : Relu(sum + biases[j]);
      }
      return output;
    }

    public double Train(float[] inputs, int targetDigit)
    {
      // 1. FORWARD PASS
      List<double[]> allOutputs = new List<double[]>();
      double[] current = inputs.Select(x => (double)x).ToArray();
      allOutputs.Add(current);

      for (int i = 0; i < _weights.Count; i++)
      {
        current = CalculateLayer(current, _weights[i], _biases[i], i == _weights.Count - 1);
        allOutputs.Add(current);
      }

      // 2. ERRORE OUTPUT
      double[] finalOutputs = allOutputs.Last();
      double[] targets = new double[_layerSizes.Last()];
      targets[targetDigit] = 1.0;

      double sumSqError = 0;
      double[] currentErrors = new double[targets.Length];
      for (int i = 0; i < targets.Length; i++)
      {
        currentErrors[i] = targets[i] - finalOutputs[i];
        sumSqError += Math.Pow(currentErrors[i], 2); // Accumulo errore
      }

      // 3. BACKPROPAGATION
      for (int i = _weights.Count - 1; i >= 0; i--)
      {
        double[] lIn = allOutputs[i];
        double[] lOut = allOutputs[i + 1];
        bool isLast = (i == _weights.Count - 1);

        double[] gradients = new double[lOut.Length];
        for (int j = 0; j < lOut.Length; j++)
        {
          double deriv = isLast ? SigmoidDerivative(lOut[j]) : ReluDerivative(lOut[j]);
          gradients[j] = currentErrors[j] * deriv * _learningRate;
        }

        double[] nextErrors = new double[lIn.Length];
        for (int k = 0; k < lIn.Length; k++)
        {
          for (int j = 0; j < lOut.Length; j++)
          {
            nextErrors[k] += currentErrors[j] * _weights[i][k, j];
            _weights[i][k, j] += gradients[j] * lIn[k];
          }
        }
        for (int j = 0; j < lOut.Length; j++) _biases[i][j] += gradients[j];
        currentErrors = nextErrors;
      }
      return sumSqError / targets.Length;
    }

    /// <summary>
    /// Genera una matrice con valori a caso tra -1 e 1
    /// </summary>
    /// <param name="rows"></param>
    /// <param name="colums"></param>
    /// <returns></returns>
    private double[,] CreateRandomMatrix(int rows, int colums)
    {
      double[,] matrix = new double[rows, colums];

      for (int i = 0; i < rows; i++)
      {
        for (int j = 0; j < colums; j++)
        {
          matrix[i, j] = _rnd.NextDouble() * 2 - 1;
        }
      }

      return matrix;
    }

    /// <summary>
    /// Genera un array con valori a caso tra -1 e 1
    /// </summary>
    /// <param name="size"></param>
    /// <returns></returns>
    private double[] CreateRandomArray(int size)
    {
      double[] array = new double[size];

      for (int i = 0; i < size; i++)
      {
        array[i] = _rnd.NextDouble() * 2 - 1;
      }

      return array;
    }

    public void LoadWeights(string folderPath)
    {
      // 1. Leggiamo l'architettura
      string archStr = File.ReadAllText(Path.Combine(folderPath, "architecture.txt"));
      _layerSizes = archStr.Split(';').Select(int.Parse).ToArray();

      // 2. Prepariamo le liste
      _weights.Clear();
      _biases.Clear();

      // 3. Carichiamo i dati per ogni connessione
      for (int i = 0; i < _layerSizes.Length - 1; i++)
      {
        int rows = _layerSizes[i];
        int cols = _layerSizes[i + 1];

        _weights.Add(LoadMatrix(Path.Combine(folderPath, $"weights_{i}.txt"), rows, cols));

        double[] b = File.ReadAllLines(Path.Combine(folderPath, $"bias_{i}.txt"))
                         .Select(double.Parse).ToArray();
        _biases.Add(b);
      }
    }
    public void SaveWeights(string folderPath)
    {
      Directory.CreateDirectory(folderPath);

      // 1. Salviamo la struttura (quanti layer e quanti nodi)
      File.WriteAllText(Path.Combine(folderPath, "architecture.txt"), string.Join(";", _layerSizes));

      // 2. Salviamo ogni matrice di pesi e ogni bias con un indice
      for (int i = 0; i < _weights.Count; i++)
      {
        SaveMatrix(_weights[i], Path.Combine(folderPath, $"weights_{i}.txt"));
        File.WriteAllLines(Path.Combine(folderPath, $"bias_{i}.txt"), _biases[i].Select(b => b.ToString()));
      }
    }
    private void SaveMatrix(double[,] matrix, string path)
    {
      using var sw = new StreamWriter(path);
      for (int i = 0; i < matrix.GetLength(0); i++)
      {
        var row = new List<double>();
        for (int j = 0; j < matrix.GetLength(1); j++) row.Add(matrix[i, j]);
        sw.WriteLine(string.Join(";", row));
      }
    }
    private double[,] LoadMatrix(string path, int rows, int cols)
    {
      double[,] matrix = new double[rows, cols];
      string[] lines = File.ReadAllLines(path);

      for (int i = 0; i < rows; i++)
      {
        // Usiamo lo stesso separatore ";" usato in SaveMatrix
        string[] values = lines[i].Split(';');
        for (int j = 0; j < cols; j++)
        {
          matrix[i, j] = double.Parse(values[j]);
        }
      }
      return matrix;
    }
  }
}
