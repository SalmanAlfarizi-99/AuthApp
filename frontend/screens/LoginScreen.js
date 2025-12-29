import React, { useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, StyleSheet, Alert } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';


export default function LoginScreen({ navigation }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');

  // Hardcoded username & password
  const VALID_USERNAME = "safari";
  const VALID_PASSWORD = "313";

  const handleLogin = () => {
    if (username === VALID_USERNAME && password === VALID_PASSWORD) {
      navigation.replace('Report'); // replace supaya tidak bisa kembali ke login dengan tombol back
    } else {
      Alert.alert("Login Gagal", "Username atau password salah");
    }
  };

  return (
    <LinearGradient colors={['#3c49fcff', '#c6fafaff']} style={styles.gradient}>
      <View style={styles.container}>
        <Text style={styles.titleup}>🔐 Login Admin</Text>
        <Text style={styles.titledw}>Masukan Username dan Password dengan Benar</Text>

        <TextInput
          placeholder="Username"
          value={username}
          onChangeText={setUsername}
          style={styles.input}
          autoCapitalize="none"
        />
        <TextInput
          placeholder="Password"
          value={password}
          onChangeText={setPassword}
          style={styles.input}
          secureTextEntry
        />

        <TouchableOpacity onPress={handleLogin} style={styles.buttonWrapper}>
          <LinearGradient
            colors={['#10b981', '#10b981']}
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={styles.gradientButton}
          >
            <Text style={styles.buttonText}>Login</Text>
          </LinearGradient>
        </TouchableOpacity>
      </View>
    </LinearGradient>
  );
}

const styles = StyleSheet.create({
  gradient: {
    flex: 1
  },
  container: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 25,
  },
  titleup: {
    fontSize: 24,
    fontWeight: '700',
    color: '#fff',
    marginBottom: 10,
  },
  titledw: {
    fontSize: 13,
    fontWeight: '700',
    color: '#2e2e2eff',
    marginBottom: 20,
  },
  input: {
    width: '100%',
    backgroundColor: '#fff',
    padding: 12,
    borderRadius: 8,
    marginBottom: 15,
    fontSize: 16,
  },
  buttonWrapper: {
    
    borderRadius: 12,
    overflow: 'hidden',
    width: 180,
  },
  gradientButton: {
    paddingVertical: 14,
    borderRadius: 10,
    alignItems: 'center',
    elevation: 3,
  },
  buttonText: {
    color: '#fff',
    fontSize: 17,
    fontWeight: '600',
  },
});
