import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:http/http.dart' as http;
import 'ml_service.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final mlService = MLService();
  await mlService.initialize();
  runApp(MyApp(mlService: mlService));
}

class MyApp extends StatelessWidget {
  final MLService mlService;
  const MyApp({super.key, required this.mlService});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Vehicle Classifier',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal, brightness: Brightness.light),
        useMaterial3: true,
        inputDecorationTheme: InputDecorationTheme(
          border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
          filled: true,
          fillColor: Colors.grey.shade50,
          contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        ),
        cardTheme: CardThemeData(
          elevation: 2,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
          color: Colors.white,
        ),
      ),
      home: MainNavigation(mlService: mlService),
    );
  }
}

class MainNavigation extends StatefulWidget {
  final MLService mlService;
  const MainNavigation({super.key, required this.mlService});

  @override
  State<MainNavigation> createState() => _MainNavigationState();
}

class _MainNavigationState extends State<MainNavigation> {
  int _currentIndex = 0;
  int _historyKeyCounter = 0; // Trigger untuk memuat ulang riwayat

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: IndexedStack(
        index: _currentIndex,
        children: [
          VehicleClassifierForm(
            mlService: widget.mlService,
            onHistoryAdded: () {
              setState(() {
                _historyKeyCounter++; // Paksa HistoryScreen untuk reload
              });
            },
          ),
          HistoryScreen(key: ValueKey(_historyKeyCounter)),
        ],
      ),
      bottomNavigationBar: BottomNavigationBar(
        currentIndex: _currentIndex,
        onTap: (index) => setState(() => _currentIndex = index),
        selectedItemColor: Colors.teal,
        items: const [
          BottomNavigationBarItem(icon: Icon(Icons.speed), label: "Prediksi"),
          BottomNavigationBarItem(icon: Icon(Icons.history), label: "Riwayat"),
        ],
      ),
    );
  }
}

class VehicleClassifierForm extends StatefulWidget {
  final MLService mlService;
  final VoidCallback onHistoryAdded;
  const VehicleClassifierForm({super.key, required this.mlService, required this.onHistoryAdded});

  @override
  State<VehicleClassifierForm> createState() => _VehicleClassifierFormState();
}

class _VehicleClassifierFormState extends State<VehicleClassifierForm> {
  final _formKey = GlobalKey<FormState>();
  
  bool _isOfflineMode = true; // Toggle Mode

  final TextEditingController _urlController = TextEditingController(text: "http://10.0.2.2:5000/predict");
  final TextEditingController _hpController = TextEditingController();
  final TextEditingController _torqueController = TextEditingController();
  final TextEditingController _fuelController = TextEditingController();
  final TextEditingController _priceController = TextEditingController();
  final TextEditingController _doorsController = TextEditingController();
  final TextEditingController _cylindersController = TextEditingController();
  final TextEditingController _yearController = TextEditingController();

  String _transmission = "Automatic";
  final List<String> _transmissionOptions = ["Manual", "CVT", "AMT", "DCT", "Automatic", "Other"];
  
  String _drivetrain = "FWD";
  final List<String> _drivetrainOptions = ["FWD", "RWD", "AWD", "4WD", "Unknown"];

  bool _turbo = false;
  bool _hybrid = false;
  bool _diesel = false;
  bool _electric = false;

  bool _isLoading = false;

  Future<void> _submitForm() async {
    if (!_formKey.currentState!.validate()) return;
    
    setState(() => _isLoading = true);

    final Map<String, dynamic> payload = {
      "horsepower": double.tryParse(_hpController.text) ?? 0,
      "torque_lbft": double.tryParse(_torqueController.text) ?? 0,
      "fuel_economy_mpg": double.tryParse(_fuelController.text) ?? 0,
      "price_usd": double.tryParse(_priceController.text) ?? 0,
      "doors": double.tryParse(_doorsController.text) ?? 0,
      "cylinders": double.tryParse(_cylindersController.text) ?? 0,
      "model_year_start": double.tryParse(_yearController.text) ?? 0,
      "engine_turbo": _turbo ? 1.0 : 0.0,
      "engine_hybrid": _hybrid ? 1.0 : 0.0,
      "engine_diesel": _diesel ? 1.0 : 0.0,
      "engine_electric": _electric ? 1.0 : 0.0,
    };

    for (String opt in _transmissionOptions) {
      payload['transmission_$opt'] = (_transmission == opt) ? 1.0 : 0.0;
    }
    for (String opt in _drivetrainOptions) {
      payload['drivetrain_$opt'] = (_drivetrain == opt) ? 1.0 : 0.0;
    }

    try {
      String resultStr = "";
      if (_isOfflineMode) {
        if (!widget.mlService.isReady) {
          _showErrorSnackbar("Model AI Offline belum siap atau gagal dimuat.");
          setState(() => _isLoading = false);
          return;
        }
        resultStr = widget.mlService.predict(payload);
      } else {
        final response = await http.post(
          Uri.parse(_urlController.text.trim()),
          headers: {"Content-Type": "application/json"},
          body: jsonEncode(payload),
        );
        if (response.statusCode == 200) {
          final data = jsonDecode(response.body);
          resultStr = "${data["predicted_class"]} (${(data["confidence"] * 100).toStringAsFixed(1)}%)";
        } else {
          throw Exception("Server Error: ${response.statusCode}");
        }
      }

      // Save to history
      final prefs = await SharedPreferences.getInstance();
      final history = prefs.getStringList('history') ?? [];
      history.insert(0, jsonEncode({
        "date": DateTime.now().toIso8601String(),
        "result": resultStr,
        "hp": _hpController.text,
        "torque": _torqueController.text
      }));
      await prefs.setStringList('history', history);
      
      // Beritahu parent agar HistoryScreen diperbarui
      widget.onHistoryAdded();

      _showResultDialog(resultStr, _isOfflineMode);
    } catch (e) {
      _showErrorSnackbar(e.toString());
    } finally {
      setState(() => _isLoading = false);
    }
  }

  void _showResultDialog(String resultStr, bool isOffline) {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        title: Text(isOffline ? "Klasifikasi Offline" : "Klasifikasi Server", textAlign: TextAlign.center),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(isOffline ? Icons.offline_bolt : Icons.cloud_done, size: 80, color: Colors.teal),
            const SizedBox(height: 16),
            Text(
              resultStr,
              style: const TextStyle(fontSize: 24, fontWeight: FontWeight.bold, color: Colors.teal),
              textAlign: TextAlign.center,
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text("Tutup", style: TextStyle(fontSize: 16)),
          ),
        ],
      ),
    );
  }

  void _showErrorSnackbar(String msg) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg), backgroundColor: Colors.redAccent));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.grey.shade100,
      appBar: AppBar(
        title: const Text('Vehicle Classifier', style: TextStyle(fontWeight: FontWeight.bold)),
        backgroundColor: Colors.teal,
        foregroundColor: Colors.white,
        centerTitle: true,
        elevation: 0,
        actions: [
          Row(
            children: [
              const Text("Offline", style: TextStyle(fontWeight: FontWeight.bold)),
              Switch(
                value: _isOfflineMode,
                activeColor: Colors.white,
                onChanged: (val) => setState(() => _isOfflineMode = val),
              ),
            ],
          )
        ],
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16.0),
          child: Form(
            key: _formKey,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (!_isOfflineMode)
                  _buildCard(
                    title: "Koneksi Server Flask",
                    icon: Icons.wifi,
                    children: [
                      TextFormField(
                        controller: _urlController,
                        decoration: const InputDecoration(labelText: "URL Endpoint Flask"),
                        validator: (val) => val!.isEmpty ? "URL tidak boleh kosong" : null,
                      ),
                    ],
                  ),
                if (!_isOfflineMode) const SizedBox(height: 16),
                _buildCard(
                  title: "Spesifikasi Numerik",
                  icon: Icons.speed,
                  children: [
                    _buildNumericField(_hpController, "Horsepower", "Contoh: 150"),
                    const SizedBox(height: 12),
                    _buildNumericField(_torqueController, "Torque (lb-ft)", "Contoh: 200"),
                    const SizedBox(height: 12),
                    _buildNumericField(_fuelController, "Fuel Economy (MPG)", "Contoh: 30"),
                    const SizedBox(height: 12),
                    _buildNumericField(_priceController, "Price (USD)", "Contoh: 25000"),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        Expanded(child: _buildNumericField(_doorsController, "Doors", "Contoh: 4")),
                        const SizedBox(width: 12),
                        Expanded(child: _buildNumericField(_cylindersController, "Cylinders", "Contoh: 4")),
                      ],
                    ),
                    const SizedBox(height: 12),
                    _buildNumericField(_yearController, "Model Year", "Contoh: 2023"),
                  ],
                ),
                const SizedBox(height: 16),
                _buildCard(
                  title: "Kategori & Tipe Mesin",
                  icon: Icons.category,
                  children: [
                    DropdownButtonFormField<String>(
                      value: _transmission,
                      decoration: const InputDecoration(labelText: "Transmission"),
                      items: _transmissionOptions.map((e) => DropdownMenuItem(value: e, child: Text(e))).toList(),
                      onChanged: (val) => setState(() => _transmission = val!),
                    ),
                    const SizedBox(height: 12),
                    DropdownButtonFormField<String>(
                      value: _drivetrain,
                      decoration: const InputDecoration(labelText: "Drivetrain"),
                      items: _drivetrainOptions.map((e) => DropdownMenuItem(value: e, child: Text(e))).toList(),
                      onChanged: (val) => setState(() => _drivetrain = val!),
                    ),
                    const SizedBox(height: 16),
                    const Text("Engine Flags", style: TextStyle(fontWeight: FontWeight.bold)),
                    const SizedBox(height: 8),
                    Wrap(
                      spacing: 8,
                      runSpacing: 0,
                      children: [
                        FilterChip(label: const Text("Turbo"), selected: _turbo, onSelected: (val) => setState(() => _turbo = val)),
                        FilterChip(label: const Text("Hybrid"), selected: _hybrid, onSelected: (val) => setState(() => _hybrid = val)),
                        FilterChip(label: const Text("Diesel"), selected: _diesel, onSelected: (val) => setState(() => _diesel = val)),
                        FilterChip(label: const Text("Electric"), selected: _electric, onSelected: (val) => setState(() => _electric = val)),
                      ],
                    )
                  ],
                ),
                const SizedBox(height: 24),
                ElevatedButton(
                  onPressed: _isLoading ? null : _submitForm,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _isOfflineMode ? Colors.teal : Colors.blueAccent,
                    foregroundColor: Colors.white,
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    elevation: 2,
                  ),
                  child: _isLoading
                      ? const SizedBox(height: 24, width: 24, child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2))
                      : Text(
                          _isOfflineMode ? "KLASIFIKASIKAN OFFLINE" : "KLASIFIKASIKAN (SERVER)",
                          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold, letterSpacing: 1),
                        ),
                ),
                const SizedBox(height: 24),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildCard({required String title, required IconData icon, required List<Widget> children}) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(icon, color: Colors.teal),
                const SizedBox(width: 8),
                Text(title, style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: Colors.teal)),
              ],
            ),
            const Divider(height: 24, thickness: 1),
            ...children,
          ],
        ),
      ),
    );
  }

  Widget _buildNumericField(TextEditingController controller, String label, String hint) {
    return TextFormField(
      controller: controller,
      keyboardType: const TextInputType.numberWithOptions(decimal: true),
      decoration: InputDecoration(labelText: label, hintText: hint),
      validator: (val) {
        if (val == null || val.isEmpty) return "Wajib diisi";
        if (double.tryParse(val) == null) return "Harus angka";
        return null;
      },
    );
  }
}

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<Map<String, dynamic>> _history = [];

  @override
  void initState() {
    super.initState();
    _loadHistory();
  }

  Future<void> _loadHistory() async {
    final prefs = await SharedPreferences.getInstance();
    final List<String> historyStrings = prefs.getStringList('history') ?? [];
    setState(() {
      _history = historyStrings.map((e) => jsonDecode(e) as Map<String, dynamic>).toList();
    });
  }

  Future<void> _clearHistory() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove('history');
    setState(() {
      _history = [];
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.grey.shade100,
      appBar: AppBar(
        title: const Text('Riwayat Klasifikasi', style: TextStyle(fontWeight: FontWeight.bold)),
        backgroundColor: Colors.teal,
        foregroundColor: Colors.white,
        actions: [
          IconButton(
            icon: const Icon(Icons.delete),
            onPressed: _clearHistory,
          )
        ],
      ),
      body: _history.isEmpty
          ? const Center(child: Text("Belum ada riwayat."))
          : ListView.builder(
              itemCount: _history.length,
              itemBuilder: (context, index) {
                final item = _history[index];
                final date = DateTime.parse(item['date']);
                return Card(
                  margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                  child: ListTile(
                    leading: const CircleAvatar(
                      backgroundColor: Colors.teal,
                      child: Icon(Icons.directions_car, color: Colors.white),
                    ),
                    title: Text(item['result'], style: const TextStyle(fontWeight: FontWeight.bold)),
                    subtitle: Text('HP: ${item['hp']}, Torque: ${item['torque']} | ${date.day}/${date.month} ${date.hour}:${date.minute}'),
                  ),
                );
              },
            ),
    );
  }
}
