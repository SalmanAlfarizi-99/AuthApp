import React from 'react';
import { View, Text, StyleSheet, Image, TouchableOpacity } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';

const HomeScreen = ({ navigation }) => {
  return (
    <LinearGradient colors={['#3c49fcff', '#c6fafaff']} style={styles.gradient}>
    <View style={styles.container}>
      <Image source={require('../assets/logo.png')} style={styles.logo} />
      <Text style={styles.title}>Aplikasi Autentikasi Wajah Secara Real-Time</Text>
      <Text style={styles.subtitle}>Silakan klik mulai kamera untuk autentikasi wajah.</Text>
      
      <View style={styles.buttonContainer}>
        {/* Tombol Mulai Kamera */}
        <TouchableOpacity onPress={() => navigation.navigate('Liveness')} style={styles.buttonWrapper}>
          <LinearGradient
            colors={['#143694ff', '#143694ff']} // Biru gradasi
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={styles.gradientButton}
          >
            <Text style={styles.buttonText}>📷 Mulai Kamera</Text>
          </LinearGradient>
        </TouchableOpacity>

        {/* Tombol Lihat Laporan */}
        <TouchableOpacity onPress={() => navigation.navigate('Login')} style={styles.buttonWrapper}>
          <LinearGradient
            colors={['#10b981', '#10b981']} // Hijau gradasi
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={styles.gradientButton}
          >
            <Text style={styles.buttonText}>📁 Lihat Semua Laporan</Text>
          </LinearGradient>
        </TouchableOpacity>
      </View>
    </View>
  </LinearGradient>
  );
};

export default HomeScreen;


const styles = StyleSheet.create({
  gradient: {
    flex: 1
  },
  container: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 20,
  },
  logo: {
    width: 185,
    height: 185,
    resizeMode: 'contain',
    marginBottom: 25,
    elevation: 0,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
  },
  title: {
    fontSize: 26,
    fontWeight: '700',
    color: '#06080cff',
    marginBottom: 8,
    textAlign: 'center'
  },
  subtitle: {
    fontSize: 16,
    color: '#090b0eff',
    textAlign: 'center',
    marginBottom: 35,
    paddingHorizontal: 10,
  },
  buttonContainer: {
    width: '75%',
  },
  buttonWrapper: {
    marginBottom: 15,
    borderRadius: 12,
    overflow: 'hidden',
  },
  gradientButton: {
    paddingVertical: 14,
    borderRadius: 10,
    alignItems: 'center',
    elevation: 3,
  },
  buttonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: 0.5,
  },
});
