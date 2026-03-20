using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AppProvaReteNeurale.Models
{
  class SimpleNeuralNetwork
  {
    private int _inputNodes = 784;
    private int _hiddenNodes = 128;
    private int _outputNodes = 10;
    private double _learningRate = 0.1;

    private double[,] _weightsIH; // Input -> Hidden
    private double[,] _weightsHO; // Hidden -> Output

    private double[] _biasH;
    private double[] _biasO;

    private Random _rnd = new Random();

    public SimpleNeuralNetwork() 
    {
      _weightsIH = CreateRandomMatrix(_inputNodes, _hiddenNodes);
      _weightsHO = CreateRandomMatrix(_hiddenNodes, _outputNodes);

      _biasH = CreateRandomArray(_hiddenNodes);
      _biasO = CreateRandomArray(_outputNodes);
    }

    private double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    /// <summary>
    /// Calcola l'array di Output dal quale si estrae il valore predetto
    /// </summary>
    /// <param name="inputs"></param>
    /// <returns></returns>
    public double[] Predict(float[] inputs)
    {
      double[] hidden = CalculateHiddenLayer(inputs);
      double[] output = CalculateOutputLayer(hidden);
      return output;
    }

    private double[] CalculateHiddenLayer(float[] inputs)
    {
      double[] hidden = new double[_hiddenNodes];

      for (int j = 0; j < _hiddenNodes; j++)
      {
        double sum = 0;
        for (int i = 0; i < _inputNodes; i++)
        {
          // Moltiplichiamo l'input per il peso corrispondente
          sum += inputs[i] * _weightsIH[i, j];
        }
        // Aggiungiamo il Bias e applichiamo la funzione di attivazione
        hidden[j] = Sigmoid(sum + _biasH[j]);
      }

      return hidden;
    }

    private double[] CalculateOutputLayer(double[] hiddenValues)
    {
      double[] output = new double[_outputNodes];

      for (int j = 0; j < _outputNodes; j++)
      {
        double sum = 0;
        for (int i = 0; i < _hiddenNodes; i++)
        {
          // Moltiplichiamo l'output del layer precedente per i pesi HO
          sum += hiddenValues[i] * _weightsHO[i, j];
        }
        // Aggiungiamo il Bias e applichiamo la funzione di attivazione
        output[j] = Sigmoid(sum + _biasO[j]);
      }

      return output;
    }

    public double Train(float[] inputs, int targetDigit)
    {
      // --- 1. FORWARD PASS (esattamente come Predict, ma salviamo i risultati intermedi) ---
      // Dobbiamo sapere cosa hanno risposto i neuroni hidden per poterli correggere
      double[] hidden = CalculateHiddenLayer(inputs);
      double[] outputs = CalculateOutputLayer(hidden);

      // --- 2. CALCOLO ERRORE OUTPUT ---
      // Il 'target' sarà un array di 10 elementi: tutti 0 tranne quello della cifra corretta (che è 1)
      double[] targetArray = new double[10];
      targetArray[targetDigit] = 1.0;

      double sumError = 0;
      double[] outputErrors = new double[10];
      for (int i = 0; i < 10; i++)
      {
        outputErrors[i] = targetArray[i] - outputs[i];
        // Sommiamo il quadrato dell'errore per monitorare la performance
        sumError += Math.Pow(outputErrors[i], 2);
      }

      // --- 3 BACKPROPAGATION: DA OUTPUT A HIDDEN ---
      // Calcoliamo il gradiente per lo strato di output
      double[] outputGradients = new double[_outputNodes];
      for (int i = 0; i < _outputNodes; i++)
      {
        // Errore * Derivata * LearningRate
        outputGradients[i] = outputErrors[i] * SigmoidDerivative(outputs[i]) * _learningRate;
      }

      // Aggiorniamo i pesi HO (Hidden -> Output) e i BiasO
      for (int j = 0; j < _outputNodes; j++)
      {
        for (int i = 0; i < _hiddenNodes; i++)
        {
          _weightsHO[i, j] += outputGradients[j] * hidden[i];
        }
        _biasO[j] += outputGradients[j];
      }

      // --- 4. BACKPROPAGATION: DA HIDDEN A INPUT ---
      // Calcoliamo l'errore dello strato nascosto (proporzionale ai pesi)
      double[] hiddenErrors = new double[_hiddenNodes];
      for (int i = 0; i < _hiddenNodes; i++)
      {
        double error = 0;
        for (int j = 0; j < _outputNodes; j++)
        {
          error += outputErrors[j] * _weightsHO[i, j];
        }
        hiddenErrors[i] = error;
      }

      // Calcoliamo il gradiente per lo strato nascosto
      double[] hiddenGradients = new double[_hiddenNodes];
      for (int i = 0; i < _hiddenNodes; i++)
      {
        hiddenGradients[i] = hiddenErrors[i] * SigmoidDerivative(hidden[i]) * _learningRate;
      }

      // Aggiorniamo i pesi IH (Input -> Hidden) e i BiasH
      for (int j = 0; j < _hiddenNodes; j++)
      {
        for (int i = 0; i < _inputNodes; i++)
        {
          _weightsIH[i, j] += hiddenGradients[j] * inputs[i];
        }
        _biasH[j] += hiddenGradients[j];
      }

      return sumError / _outputNodes;
    }

    private double SigmoidDerivative(double val)
    {
      // Con val che è l'output di un neurone (che è già stato passato nella Sigmoide)
      return val * (1.0 - val);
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

    public void SaveWeights(string folderPath)
    {
      Directory.CreateDirectory(folderPath);

      // Salviamo le matrici dei pesi come semplici file di testo
      SaveMatrix(_weightsIH, Path.Combine(folderPath, "weightsIH.txt"));
      SaveMatrix(_weightsHO, Path.Combine(folderPath, "weightsHO.txt"));
      File.WriteAllLines(Path.Combine(folderPath, "biasH.txt"), _biasH.Select(b => b.ToString()));
      File.WriteAllLines(Path.Combine(folderPath, "biasO.txt"), _biasO.Select(b => b.ToString()));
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

    public void LoadWeights(string folderPath)
    {
      _weightsIH = LoadMatrix(Path.Combine(folderPath, "weightsIH.txt"), _inputNodes, _hiddenNodes);
      _weightsHO = LoadMatrix(Path.Combine(folderPath, "weightsHO.txt"), _hiddenNodes, _outputNodes);

      _biasH = File.ReadAllLines(Path.Combine(folderPath, "biasH.txt")).Select(double.Parse).ToArray();
      _biasO = File.ReadAllLines(Path.Combine(folderPath, "biasO.txt")).Select(double.Parse).ToArray();
    }

    private double[,] LoadMatrix(string path, int rows, int cols)
    {
      double[,] matrix = new double[rows, cols];
      string[] lines = File.ReadAllLines(path);

      for (int i = 0; i < rows; i++)
      {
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
