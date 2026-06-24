using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

public class MovieData
{
    [LoadColumn(0)]
    public string Tytul { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Gatunek { get; set; } = string.Empty;

    [LoadColumn(2)]
    public bool Lubiany { get; set; }

    [LoadColumn(3)]
    public float Rok { get; set; }

    [LoadColumn(4)]
    public float Ocena { get; set; }

    [LoadColumn(5)]
    public string Rezyser { get; set; } = string.Empty;
}

public class MoviePrediction
{
    [ColumnName("PredictedLabel")]
    public bool Prediction { get; set; }

    public float Score { get; set; }
}

class Program
{
    static void Main(string[] args)
    {
        // 1) Tworzymy kontekst ML.NET
        MLContext mlContext = new MLContext();

        // 2) Wczytujemy dane z pliku CSV
        string dataPath = "filmy.csv";

        IDataView dataView = mlContext.Data.LoadFromTextFile<MovieData>(
            path: dataPath,
            hasHeader: true,
            separatorChar: ',');

        // 3) Dzielimy dane na zbiór treningowy i testowy
        var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);

        var trainData = split.TrainSet;
        var testData = split.TestSet;

        // 4) Tworzymy pipeline:
        // - kodujemy tekstowe kolumny Gatunek i Rezyser na liczby
        // - łączymy wszystkie cechy w kolumnę Features
        // - trenujemy model klasyfikacji binarnej
        var pipeline = mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "GatunekEncoded",
                inputColumnName: nameof(MovieData.Gatunek))
            .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "RezyserEncoded",
                inputColumnName: nameof(MovieData.Rezyser)))
            .Append(mlContext.Transforms.Concatenate(
                "Features",
                "GatunekEncoded",
                "RezyserEncoded",
                nameof(MovieData.Rok),
                nameof(MovieData.Ocena)))
            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(MovieData.Lubiany),
                featureColumnName: "Features"));

        // 5) Trenujemy model na danych treningowych
        var model = pipeline.Fit(trainData);

        Console.WriteLine("Model wytrenowany!");

        // 6) Sprawdzamy jakość modelu na danych testowych
        var predictions = model.Transform(testData);

        var metrics = mlContext.BinaryClassification.Evaluate(
            data: predictions,
            labelColumnName: nameof(MovieData.Lubiany),
            scoreColumnName: "Score");

        Console.WriteLine();
        Console.WriteLine("=== Metryki modelu ===");
        Console.WriteLine($"Accuracy:  {metrics.Accuracy:F2}");
        Console.WriteLine($"Precision: {metrics.PositivePrecision:F2}");
        Console.WriteLine($"Recall:    {metrics.PositiveRecall:F2}");

        // 7) Zapisujemy model do pliku
        // mlContext.Model.Save(model, trainData.Schema, "ModelFilmy.zip");

        // Console.WriteLine();
        // Console.WriteLine("Model zapisany do pliku ModelFilmy.zip");

        // 8) Tworzymy silnik predykcji
        var predEngine = mlContext.Model.CreatePredictionEngine<MovieData, MoviePrediction>(model);

        // 9) Przykładowa predykcja dla filmu wpisanego w kodzie
        var nowyFilm = new MovieData
        {
            Tytul = "Testowy Horror",
            Gatunek = "Horror",
            Rok = 2020,
            Ocena = 7.5f,
            Rezyser = "Wan"
        };

        var wynik = predEngine.Predict(nowyFilm);

        Console.WriteLine();
        Console.WriteLine("=== Przykładowa predykcja ===");
        Console.WriteLine($"Czy film '{nowyFilm.Tytul}' będzie lubiany? {wynik.Prediction} (Score: {wynik.Score})");

        // 10) Interaktywne wprowadzanie filmów przez użytkownika
        Console.WriteLine();
        Console.WriteLine("Wpisz 'exit' w tytule filmu, aby zakończyć.");
        Console.WriteLine();

        while (true)
        {
            Console.Write("Tytuł: ");
            string tytul = Console.ReadLine() ?? "";

            if (tytul.ToLower() == "exit")
            {
                break;
            }

            Console.Write("Gatunek, np. Horror, Komedia, Akcja: ");
            string gatunek = Console.ReadLine() ?? "";

            Console.Write("Rok: ");
            int rok;

            while (!int.TryParse(Console.ReadLine(), out rok))
            {
                Console.Write("Błędna wartość. Podaj liczbę całkowitą: ");
            }

            Console.Write("Ocena, np. 7.5 albo 7,5: ");
            float ocena;

            while (!TryParseFloat(Console.ReadLine(), out ocena))
            {
                Console.Write("Błędna wartość. Podaj liczbę zmiennoprzecinkową: ");
            }

            Console.Write("Reżyser, np. Spielberg: ");
            string rezyser = Console.ReadLine() ?? "";

            var userFilm = new MovieData
            {
                Tytul = tytul,
                Gatunek = gatunek,
                Rok = rok,
                Ocena = ocena,
                Rezyser = rezyser
            };

            var result = predEngine.Predict(userFilm);

            Console.WriteLine();
            Console.WriteLine($"Przewidywany wynik: {result.Prediction} (Score: {result.Score})");
            Console.WriteLine();
        }
    }

    static bool TryParseFloat(string? input, out float value)
    {
        input = input?.Replace(',', '.');

        return float.TryParse(
            input,
            NumberStyles.Float,
            CultureInfo.InvariantCulture,
            out value);
    }
}