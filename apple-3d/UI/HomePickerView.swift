//
//  HomePickerView.swift
//  apple-3d
//

import SwiftUI
import PhotosUI

struct HomePickerView: View {
    @Environment(AppModel.self) private var app
    @State private var selection: PhotosPickerItem?

    var body: some View {
        VStack(spacing: 24) {
            Spacer()

            Image(systemName: "cube.transparent")
                .font(.system(size: 72, weight: .thin))
                .foregroundStyle(.tint)

            VStack(spacing: 10) {
                Text("Spatial Photo")
                    .font(.largeTitle.bold())
                    .foregroundStyle(.white)
                Text("Turn any photo into a 3D scene you can look around by tilting your phone.")
                    .font(.body)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 44)
            }

            Spacer()

            PhotosPicker(selection: $selection, matching: .images, photoLibrary: .shared()) {
                Label("Choose Photo", systemImage: "photo.on.rectangle.angled")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 16)
                    .background(.tint, in: .capsule)
                    .foregroundStyle(.white)
            }
            .padding(.horizontal, 40)
            .padding(.bottom, 40)
        }
        .onChange(of: selection) { _, newValue in
            guard let newValue else { return }
            Task {
                await app.convert(newValue)
                selection = nil
            }
        }
    }
}
