package com.huggi.app;

import android.Manifest;
import android.app.Activity;
import android.content.ContentValues;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.OutputStream;
import java.util.Locale;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.UUID;

public class MainActivity extends Activity {
    private static final int REQUEST_WRITE_STORAGE = 4107;
    private WebView webView;
    private String pendingImageBase64;
    private String pendingImageName;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        webView = new WebView(this);
        webView.setWebViewClient(new WebViewClient());
        webView.setWebChromeClient(new WebChromeClient());
        webView.getSettings().setJavaScriptEnabled(true);
        webView.getSettings().setDomStorageEnabled(true);
        webView.addJavascriptInterface(new ImageSaver(), "AndroidHuggi");
        webView.setBackgroundColor(0xFF10131C);
        setContentView(webView);
        webView.loadUrl("file:///android_asset/index.html");
    }

    private class ImageSaver {
        @JavascriptInterface
        public void saveImage(String base64, String name) {
            if (base64 == null || base64.isEmpty()) {
                reportSave(false, "Изображение пустое — сохранить его не удалось.");
                return;
            }
            String safeName = (name == null || name.trim().isEmpty()) ? "huggi-image.png" : name.replaceAll("[^a-zA-Z0-9._-]", "_");
            if (!safeName.toLowerCase().endsWith(".png") && !safeName.toLowerCase().endsWith(".jpg") && !safeName.toLowerCase().endsWith(".jpeg")) safeName += ".png";
            if (Build.VERSION.SDK_INT < 29 && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
                pendingImageBase64 = base64;
                pendingImageName = safeName;
                runOnUiThread(() -> requestPermissions(new String[]{Manifest.permission.WRITE_EXTERNAL_STORAGE}, REQUEST_WRITE_STORAGE));
                return;
            }
            saveImageToGallery(base64, safeName);
        }
    }

    private void saveImageToGallery(String base64, String name) {
        new Thread(() -> {
            try {
                byte[] bytes = Base64.decode(base64, Base64.DEFAULT);
                String mime = name.toLowerCase().endsWith(".jpg") || name.toLowerCase().endsWith(".jpeg") ? "image/jpeg" : "image/png";
                String extension = mime.equals("image/jpeg") ? ".jpg" : ".png";
                String base = name.replaceAll("(?i)\\.(png|jpe?g)$", "");
                String uniqueName = base + "_" + new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(new Date()) + "_" + UUID.randomUUID().toString().substring(0, 8) + extension;
                ContentValues values = new ContentValues();
                values.put(MediaStore.Images.Media.DISPLAY_NAME, uniqueName);
                values.put(MediaStore.Images.Media.MIME_TYPE, mime);
                if (Build.VERSION.SDK_INT >= 29) {
                    values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Huggi");
                    values.put(MediaStore.Images.Media.IS_PENDING, 1);
                }
                Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
                if (uri == null) throw new Exception("Android не создал файл изображения.");
                try (OutputStream output = getContentResolver().openOutputStream(uri, "w")) {
                    if (output == null) throw new Exception("Не удалось открыть файл для записи.");
                    output.write(bytes);
                    output.flush();
                }
                if (Build.VERSION.SDK_INT >= 29) {
                    ContentValues done = new ContentValues();
                    done.put(MediaStore.Images.Media.IS_PENDING, 0);
                    getContentResolver().update(uri, done, null, null);
                }
                reportSave(true, "Изображение сохранено в галерею · Pictures/Huggi");
            } catch (Exception e) {
                reportSave(false, "Ошибка сохранения: " + (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage()));
            }
        }).start();
    }

    private void reportSave(boolean success, String message) {
        runOnUiThread(() -> {
            if (webView != null) {
                String safe = message.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ");
                webView.evaluateJavascript("onHuggiSaveResult(" + success + ",'" + safe + "')", null);
            }
        });
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQUEST_WRITE_STORAGE) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED && pendingImageBase64 != null) {
                saveImageToGallery(pendingImageBase64, pendingImageName);
            } else {
                reportSave(false, "Нет разрешения на запись в память телефона.");
            }
            pendingImageBase64 = null;
            pendingImageName = null;
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) webView.goBack();
        else super.onBackPressed();
    }
}
