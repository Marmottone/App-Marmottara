using AppProvaReteNeurale.ViewModels;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace AppProvaReteNeurale
{
  /// <summary>
  /// Interaction logic for MainWindow.xaml
  /// </summary>
  public partial class MainWindow : Window
  {
    public MainWindow()
    {
      InitializeComponent();

      if (DataContext is MainViewModel vm)
      {
        vm.RichiediPixelCallback = () => GetRawScaledBytes(28, 28);
      }
    }

    public byte[] GetRawScaledBytes(int targetWidth, int targetHeight)
    {
      if (MyInkCanvas.Strokes.Count == 0) return null;

      int width = (int)MyInkCanvas.ActualWidth;
      int height = (int)MyInkCanvas.ActualHeight;

      // 1. Render originale
      RenderTargetBitmap rtb = new RenderTargetBitmap(width, height, 96d, 96d, PixelFormats.Default);
      rtb.Render(MyInkCanvas);

      // 2. Bounding Box (confini del disegno)
      var bounds = MyInkCanvas.Strokes.GetBounds();

      // 3. Ritaglio (Cropping)
      CroppedBitmap cropped = new CroppedBitmap(rtb, new Int32Rect(
          (int)Math.Max(0, bounds.X),
          (int)Math.Max(0, bounds.Y),
          (int)Math.Max(1, bounds.Width),
          (int)Math.Max(1, bounds.Height)));

      // 4. Centratura su Canvas Nero
      DrawingVisual dv = new DrawingVisual();
      using (DrawingContext dc = dv.RenderOpen())
      {
        dc.DrawRectangle(Brushes.Black, null, new Rect(0, 0, width, height));

        // OPZIONALE: Aggiungiamo un po' di padding (es. il numero occupa il 70% dello spazio)
        // Questo aiuta la rete perché MNIST ha numeri con bordi vuoti
        double margin = width * 0.2;
        double targetSize = width - (margin * 2);

        // Calcoliamo la scala per far stare il numero nel box centrale mantenendo le proporzioni
        double ratio = Math.Min(targetSize / bounds.Width, targetSize / bounds.Height);
        double newW = bounds.Width * ratio;
        double newH = bounds.Height * ratio;

        dc.DrawImage(cropped, new Rect((width - newW) / 2, (height - newH) / 2, newW, newH));
      }

      RenderTargetBitmap centeredRtb = new RenderTargetBitmap(width, height, 96d, 96d, PixelFormats.Default);
      centeredRtb.Render(dv);

      // 5. Scaling (CORRETTO: usiamo centeredRtb invece di rtb)
      double scaleX = (double)targetWidth / width;
      double scaleY = (double)targetHeight / height;

      TransformedBitmap scaledBitmap = new TransformedBitmap(centeredRtb, new ScaleTransform(scaleX, scaleY));
      FormatConvertedBitmap grayBitmap = new FormatConvertedBitmap(scaledBitmap, PixelFormats.Gray8, null, 0);

      byte[] pixels = new byte[targetHeight * targetWidth];
      grayBitmap.CopyPixels(pixels, targetWidth, 0);

      return pixels;
    }
  }
}